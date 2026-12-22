package com.jaato.a11ybridge

import com.jaato.a11ybridge.act.Actuator
import com.jaato.a11ybridge.act.Resolver
import com.jaato.a11ybridge.observe.Nodes
import com.jaato.a11ybridge.observe.TreeWalker
import com.jaato.a11ybridge.observe.WindowLister
import com.jaato.a11ybridge.settle.SettleDetector
import com.jaato.a11ybridge.shot.ScreenshotCapturer
import com.jaato.a11ybridge.state.ConsentGate
import com.jaato.a11ybridge.state.SessionStore
import com.jaato.a11ybridge.state.SessionConfig
import com.jaato.a11ybridge.state.SnapshotClock
import com.jaato.a11ybridge.transport.ActArgs
import com.jaato.a11ybridge.transport.CancelArgs
import com.jaato.a11ybridge.transport.ConfigureArgs
import com.jaato.a11ybridge.transport.DeviceError
import com.jaato.a11ybridge.transport.ErrorCode
import com.jaato.a11ybridge.transport.ObserveArgs
import com.jaato.a11ybridge.transport.Req
import com.jaato.a11ybridge.transport.Res
import com.jaato.a11ybridge.transport.Screen
import com.jaato.a11ybridge.transport.ShotHeader
import com.jaato.a11ybridge.transport.ShotParams
import com.jaato.a11ybridge.transport.Snapshot
import com.jaato.a11ybridge.transport.WaitForSettleArgs
import com.jaato.a11ybridge.transport.Wire
import com.jaato.a11ybridge.transport.WindowsReport
import com.jaato.a11ybridge.transport.LocalChannel
import com.jaato.a11ybridge.transport.deviceEvent
import com.jaato.a11ybridge.transport.encode
import com.jaato.a11ybridge.transport.errRes
import com.jaato.a11ybridge.transport.okRes
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.put

/**
 * Turns inbound `req` frames into handler calls and emits `res`/`event` frames (device
 * design §8). All requests are drained by a SINGLE consumer coroutine, so handlers never
 * overlap — a natural ordering guarantee, and the reason handlers must never *block* on
 * settle (`waitForSettle` arms and returns; its response is sent later by the settle callback).
 *
 * The router holds no policy. Every decision is the daemon's, arriving as `configure`,
 * `act.target`, or a `SettleConfig`.
 */
class CommandRouter(
    private val scope: CoroutineScope,
    private val session: SessionStore,
    private val settle: SettleDetector,
    private val walker: TreeWalker,
    private val resolver: Resolver,
    private val actuator: Actuator,
    private val capturer: ScreenshotCapturer,
    private val windowLister: WindowLister,
    private val ws: LocalChannel,
    private val pkgProvider: () -> String?,
    private val activityProvider: () -> String?,
    private val screenProvider: () -> Screen,
    private val onConfigApplied: (SessionConfig) -> Unit,
    /** Ask the operator to approve a scope widening (raises the consent prompt). */
    private val requestConsent: (pending: Set<String>, generation: Int) -> Unit,
    /** Take down any live consent prompt (decision made / session reset). */
    private val dismissConsent: () -> Unit,
) {
    private val inbox = Channel<String>(Channel.UNLIMITED)

    /** Human-in-the-loop authorization for the single configured daemon (device design §13). */
    private val consent = ConsentGate()

    private companion object {
        /** (Mali engine app) this app's own package: never in scope, never a gesture target. */
        val OWN_PACKAGE: String = com.jaato.maliengine.BuildConfig.APPLICATION_ID
    }

    /**
     * True while a consent prompt is on screen. Coordinate `GESTURE` actuation is suppressed
     * during this window so the daemon can't blind-tap its own "Allow" button (the modal owns the
     * screen; node-clicks already can't reach it, as our overlay is out of every packageScope).
     * Written from the UI thread (approve/deny), read from the router coroutine (act) → volatile.
     */
    @Volatile
    private var consentPromptActive = false

    init {
        scope.launch { for (frame in inbox) handleFrame(frame) }
    }

    /** Enqueue an inbound text frame for ordered handling (called from the socket thread). */
    fun submit(frame: String) {
        inbox.trySend(frame)
    }

    /** Reset to fail-closed session state (on (re)connect, before the daemon configures). */
    fun resetSession() {
        session.reset()
        // The standing consent grant survives a transport (re)connect on purpose: a network blip
        // re-`configure`d with the same scope must NOT re-prompt (device design §13). Only the
        // in-flight prompt (moot once the socket flapped) is abandoned; on reconnect the daemon
        // re-pushes configure and an unchanged scope applies silently.
        consent.abandonPending()
        consentPromptActive = false
        dismissConsent()
        settle.disarm()
        settle.applySession(session.get().settle)
    }

    /**
     * Operator approved a pending widening: fold it into the grant and push the newly-consented
     * scope live. No wire signal — the daemon simply finds observe/act now work on those apps.
     */
    fun approveConsent(generation: Int) {
        val effective = consent.approve(generation) ?: return
        session.setScope(effective.toList())
        consentPromptActive = false
        dismissConsent()
        consentEvent("allow", effective)
    }

    /** (Mali engine app) the operator's decision, as an event the controller waits for. */
    private fun consentEvent(decision: String, scope: Set<String>) {
        ws.sendText(deviceEvent("consent", buildJsonObject {
            put("decision", decision)
            put("scope", buildJsonArray { scope.sorted().forEach { add(it) } })
        }).encode())
    }

    /** Operator denied a pending widening: the packages stay out; a later configure re-prompts. */
    fun denyConsent(generation: Int) {
        if (consent.deny(generation)) {
            consentPromptActive = false
            dismissConsent()
            consentEvent("deny", consent.effective())
        }
    }

    /**
     * Void all consent and collapse the live scope immediately (daemon-settings change / explicit
     * revoke). The next widening — including re-adding a just-revoked app — prompts afresh.
     */
    fun revokeConsent() {
        consent.revoke()
        session.setScope(emptyList())
        consentPromptActive = false
        dismissConsent()
    }

    // -----------------------------------------------------------------------
    // Frame dispatch
    // -----------------------------------------------------------------------

    private suspend fun handleFrame(frame: String) {
        val req = try {
            Wire.json.decodeFromString(Req.serializer(), frame)
        } catch (e: Exception) {
            // Cannot correlate a malformed frame to an id — surface as a device error event.
            ws.sendText(
                deviceEvent(
                    "error",
                    buildJsonObject {
                        put("code", ErrorCode.INTERNAL)
                        put("message", "malformed frame: ${e.message}")
                    },
                ).encode(),
            )
            return
        }

        if (req.pv != null && req.pv != Wire.PV) {
            ws.sendText(errRes(req.id, ErrorCode.PROTOCOL_VERSION, "pv ${req.pv} unsupported").encode())
            return
        }

        val res: Res? = try {
            when (req.verb) {
                "configure" -> configure(req)
                "observe" -> observe(req)
                "windows" -> windows(req)
                "act" -> act(req)
                "screenshot" -> screenshot(req)
                "waitForSettle" -> { waitForSettle(req); null } // response is deferred to settle
                "cancel" -> cancel(req)
                "ping" -> okRes(req.id, buildJsonObject { put("t", System.currentTimeMillis()) })
                else -> errRes(req.id, ErrorCode.INTERNAL, "unknown verb ${req.verb}")
            }
        } catch (e: DeviceError) {
            errRes(req.id, e.code, e.message, e.retryAfterMs)
        } catch (e: Throwable) {
            errRes(req.id, ErrorCode.INTERNAL, e.message ?: "handler failure")
        }
        res?.let { ws.sendText(it.encode()) }
    }

    // -----------------------------------------------------------------------
    // Verb handlers (§5)
    // -----------------------------------------------------------------------

    private fun configure(req: Req): Res {
        val args = Wire.json.decodeFromJsonElement(ConfigureArgs.serializer(), req.args)
        // Authorization gate (§13): the effective packageScope is clamped to what the operator has
        // consented to for the single configured daemon. A widening beyond the consented set is
        // held pending and prompted; until approved it simply isn't in scope — fail-closed, no new
        // wire code. Only this top-level packageScope (the content/act/clock boundary) is gated;
        // SettleConfig.packageScope is timing-only (exposes neither tree content nor actions), so
        // it is left exactly as the daemon set it.
        var pendingConsent: Set<String> = emptySet()
        val effectiveArgs = if (args.packageScope != null) {
            // (Mali engine app) The controller lives in this same app: its own package (the page,
            // the control bar, the consent and approval cards) is never in scope, whatever is
            // requested, so the model can neither read nor node-click them.
            val outcome = consent.request(args.packageScope.toSet() - OWN_PACKAGE)
            if (outcome.needsConsent) {
                requestConsent(outcome.pending, outcome.generation)
                consentPromptActive = true
                pendingConsent = outcome.pending
            } else if (consentPromptActive) {
                // A re-configure that no longer widens (e.g. the daemon narrowed) makes a live
                // prompt moot — take it down and re-enable actuation.
                dismissConsent()
                consentPromptActive = false
            }
            args.copy(packageScope = outcome.effective.toList())
        } else {
            args
        }
        val cfg = session.apply(effectiveArgs)
        settle.applySession(cfg.settle)
        onConfigApplied(cfg)
        // (Mali engine app) say which apps wait for the operator's answer, so the controller waits
        // for the `consent` event instead of reading an app that is not in scope yet
        return okRes(req.id, buildJsonObject {
            put("applied", true)
            put("pending", buildJsonArray { pendingConsent.sorted().forEach { add(it) } })
        })
    }

    private fun observe(req: Req): Res {
        val args = Wire.json.decodeFromJsonElement(ObserveArgs.serializer(), req.args)
        val cfg = session.get()
        val version = SnapshotClock.current
        val screenshotRef = if (args.includeScreenshot) req.id else null
        val snapshot = walker.snapshot(
            version = version,
            scope = cfg.packageScope,
            activity = activityProvider(),
            screen = screenProvider(),
            screenshotRef = screenshotRef,
        )
        if (args.includeScreenshot) {
            val params = args.screenshot ?: cfg.screenshotDefaults
            captureAsync(params, version, ShotHeader.REASON_BUNDLED, req.id)
        }
        return okRes(req.id, Wire.json.encodeToJsonElement(Snapshot.serializer(), snapshot))
    }

    /** `windows`: non-scope-gated window metadata + foreground/launcher resolution. */
    private fun windows(req: Req): Res {
        val report = windowLister.report(activityProvider())
        return okRes(req.id, Wire.json.encodeToJsonElement(WindowsReport.serializer(), report))
    }

    private fun act(req: Req): Res {
        val args = Wire.json.decodeFromJsonElement(ActArgs.serializer(), req.args)
        // Self-approval guard (§13): a coordinate GESTURE is the only actuation that isn't bound to
        // an in-scope node, so it's the only way the daemon could tap the consent modal's "Allow".
        // While a prompt is live, suppress it and tell the daemon to retry once the operator decides.
        if (args.action == "GESTURE" && consentPromptActive) {
            throw DeviceError(
                ErrorCode.RATE_LIMITED,
                "gesture suppressed while awaiting operator consent",
                retryAfterMs = 500,
            )
        }
        // (Mali engine app) The same guard for this app's own surfaces, which share its package
        // with the controller: no coordinate gesture while an action-approval card is up, or while
        // this app itself is in front (its control bar and page are not the model's to tap).
        if (args.action == "GESTURE" && ActionApprovals.isOpen()) {
            throw DeviceError(ErrorCode.RATE_LIMITED, "gesture suppressed while awaiting operator approval",
                retryAfterMs = 500)
        }
        if (args.action == "GESTURE" && windowLister.foregroundAppPkg() == OWN_PACKAGE) {
            throw DeviceError(ErrorCode.NOT_ACTIONABLE,
                "gesture refused: the Mali engine app itself is in front; go to the Home screen first")
        }
        // Back in this app closes its own page, which hosts the controller and the model (Home and
        // Recents only send it to the background, where its foreground service keeps it running).
        if (args.action == "GLOBAL" && args.global == "BACK" && windowLister.foregroundAppPkg() == OWN_PACKAGE) {
            throw DeviceError(ErrorCode.NOT_ACTIONABLE,
                "Back refused: it would close the Mali engine app, which runs you; go to the Home screen instead")
        }
        val pkgScope = session.get().packageScope
        val needsNode = args.action != "GESTURE" && args.action != "GLOBAL"
        val resolved = if (needsNode) resolver.resolve(args.target, pkgScope) else null

        // Arm settle BEFORE performing (device §5.3) so the debounce catches the action's
        // first event. settleOverride seeds this one cycle, then reverts to session config.
        settle.arm(args.settleOverride, requestId = null, onComplete = actSettle)
        try {
            actuator.perform(resolved?.node, args)
        } catch (e: Throwable) {
            settle.disarm() // no settled will fire for a failed action
            resolved?.let { Nodes.recycle(it.node) }
            throw e
        }
        resolved?.let { Nodes.recycle(it.node) }

        val data = buildJsonObject {
            put("resolved", true)
            resolved?.matchedRef?.let { put("matchedRef", it) }
            put("matchedBy", resolved?.matchedBy ?: args.action.lowercase())
            put("settleAwaited", false)
        }
        return okRes(req.id, data)
    }

    private suspend fun screenshot(req: Req): Res {
        val params = Wire.json.decodeFromJsonElement(ShotParams.serializer(), req.args)
        val result = capturer.capture(params, version = null, ShotHeader.REASON_ON_DEMAND, correlationId = req.id)
        return result.fold(
            onSuccess = { okRes(req.id) },
            onFailure = { e ->
                if (e is DeviceError) errRes(req.id, e.code, e.message, e.retryAfterMs)
                else errRes(req.id, ErrorCode.INTERNAL, e.message ?: "screenshot failed")
            },
        )
    }

    private fun waitForSettle(req: Req) {
        val args = Wire.json.decodeFromJsonElement(WaitForSettleArgs.serializer(), req.args)
        settle.arm(args.settle, requestId = req.id) { reason, version, bundle ->
            if (bundle) captureBundledOnSettle(version)
            val data = buildJsonObject {
                put("reason", reason)
                put("snapshotVersion", version)
            }
            ws.sendText(okRes(req.id, data).encode())
        }
    }

    private fun cancel(req: Req): Res {
        val args = Wire.json.decodeFromJsonElement(CancelArgs.serializer(), req.args)
        val canceled = settle.cancel(args.target)
        if (canceled) {
            ws.sendText(errRes(args.target, ErrorCode.CANCELED, "canceled by ${req.id}").encode())
        }
        return okRes(req.id, buildJsonObject { put("canceled", canceled) })
    }

    // -----------------------------------------------------------------------
    // Settle completion → `settled` event (§6.2)
    // -----------------------------------------------------------------------

    private val actSettle = SettleDetector.OnComplete { reason, version, bundle ->
        if (bundle) captureBundledOnSettle(version)
        val data = buildJsonObject {
            put("reason", reason)
            put("snapshotVersion", version)
            pkgProvider()?.let { put("pkg", it) }
            put("hasBundledScreenshot", bundle)
        }
        ws.sendText(deviceEvent("settled", data).encode())
    }

    private fun captureBundledOnSettle(version: Long) {
        captureAsync(session.get().screenshotDefaults, version, ShotHeader.REASON_BUNDLED, "v$version")
    }

    private fun captureAsync(params: ShotParams, version: Long?, reason: String, correlationId: String) {
        scope.launch {
            capturer.capture(params, version, reason, correlationId).onFailure { e ->
                if (e is DeviceError) {
                    ws.sendText(
                        deviceEvent(
                            "screenshot_error",
                            buildJsonObject {
                                put("code", e.code)
                                e.retryAfterMs?.let { put("retryAfterMs", it) }
                            },
                        ).encode(),
                    )
                }
            }
        }
    }
}
