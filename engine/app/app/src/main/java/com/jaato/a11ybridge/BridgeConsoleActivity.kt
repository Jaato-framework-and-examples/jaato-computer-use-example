package com.jaato.a11ybridge

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import com.jaato.a11ybridge.state.BridgeStatus
import com.jaato.a11ybridge.state.Prefs
import com.jaato.maliengine.EngineForegroundService
import com.jaato.maliengine.R

/**
 * Tiny operator console: jump to Accessibility settings, the CONNECT/DISCONNECT kill switch, the
 * consent overlay grant and revoking consent. (Copied from android-bridge's MainActivity into the
 * Mali engine app: the controller is the app's own page, so there is no daemon endpoint or token.)
 * The status line reflects LIVE state — OS accessibility setting + prefs + the socket status
 * published by the service (approach A: shared [BridgeStatus]) — refreshed on a 1s tick while
 * the screen is visible. No policy here.
 */
class BridgeConsoleActivity : Activity() {

    private lateinit var statusView: TextView
    private lateinit var connectBtn: Button
    private lateinit var disconnectBtn: Button
    private lateinit var overlayBtn: Button

    private val handler = Handler(Looper.getMainLooper())
    private val tick = object : Runnable {
        override fun run() {
            updateStatus()
            handler.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        root.addView(TextView(this).apply {
            text = getString(R.string.app_name)
            textSize = 20f
            setPadding(0, 0, 0, pad / 2)
        })

        root.addView(TextView(this).apply {
            text = "Device ID: ${Prefs.deviceId(this@BridgeConsoleActivity)}"
            setPadding(0, 0, 0, pad / 2)
        })

        statusView = TextView(this).apply { setPadding(0, pad, 0, 0) }

        // CONNECT / DISCONNECT — set the persisted desire and signal the running service.
        connectBtn = Button(this).apply {
            text = "Connect"
            setOnClickListener {
                Prefs.setConnectDesired(this@BridgeConsoleActivity, true)
                BridgeAccessibilityService.instance?.applyConnectionDesire()
                updateStatus()
            }
        }
        disconnectBtn = Button(this).apply {
            text = "Disconnect"
            setOnClickListener {
                Prefs.setConnectDesired(this@BridgeConsoleActivity, false)
                BridgeAccessibilityService.instance?.applyConnectionDesire()
                updateStatus()
            }
        }
        root.addView(LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(connectBtn, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(disconnectBtn, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        })

        root.addView(Button(this).apply {
            text = "Open Accessibility settings"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        })

        // Center-screen consent modal needs the draw-over-other-apps grant; without it the prompt
        // degrades to a heads-up notification. This button deep-links to the system toggle and
        // reflects the current grant (updated in updateStatus()).
        overlayBtn = Button(this).apply {
            setOnClickListener {
                startActivity(
                    Intent(
                        Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                        Uri.parse("package:$packageName"),
                    ),
                )
            }
        }
        root.addView(overlayBtn)

        // Revoke all standing consent: the live scope collapses to nothing immediately, and the
        // controller must re-request (and the operator re-approve) each app (device design §13).
        root.addView(Button(this).apply {
            text = "Revoke controller access"
            setOnClickListener {
                BridgeAccessibilityService.instance?.onRevokeConsent()
                Toast.makeText(
                    this@BridgeConsoleActivity,
                    "Controller access revoked — apps must be re-approved.",
                    Toast.LENGTH_SHORT,
                ).show()
            }
        })

        root.addView(statusView)

        val scroll = ScrollView(this).apply {
            addView(
                root,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        setContentView(scroll)
    }

    override fun onResume() {
        super.onResume()
        ensureNotificationPermission()
        handler.post(tick) // starts the 1s status refresh
    }

    /**
     * Android 13+ requires a RUNTIME grant for POST_NOTIFICATIONS. Without it the foreground
     * service still runs (and still protects the socket), but its notification is silently
     * suppressed — unacceptable for a tool with this much authority, since that notification is
     * the user's only standing indication that the bridge is live.
     */
    private fun ensureNotificationPermission() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        val granted = checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) ==
            PackageManager.PERMISSION_GRANTED
        if (!granted) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_POST_NOTIFICATIONS)
        }
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(tick)
    }

    /** Live status: manual-disconnect → not-enabled → waiting for the page → connected. */
    private fun updateStatus() {
        val desired = Prefs.connectDesired(this)

        // Exactly one of the two buttons is actionable given the current desire.
        connectBtn.isEnabled = !desired
        disconnectBtn.isEnabled = desired

        // Consent-prompt surface: overlay when granted, else heads-up notification.
        if (Settings.canDrawOverlays(this)) {
            overlayBtn.text = "✓ Center-screen consent prompt enabled"
            overlayBtn.isEnabled = false
        } else {
            overlayBtn.text = "Enable center-screen consent prompt"
            overlayBtn.isEnabled = true
        }

        statusView.text = when {
            !desired -> "⏸ Disconnected (manual) — press CONNECT to let the app's model control the device."
            !isServiceEnabled() -> "Enable the accessibility service to let the app's model control the device."
            BridgeStatus.get() == BridgeStatus.Conn.CONNECTED -> "● Connected — the app's model can control the device."
            else -> "○ Enabled — waiting for the app's page."
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_POST_NOTIFICATIONS &&
            grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
        ) {
            // Re-post the foreground notification now that it can actually be drawn. Only if the
            // bridge is really running — a notification for an inactive bridge would mislead.
            if (BridgeAccessibilityService.instance != null) {
                startForegroundService(Intent(this, EngineForegroundService::class.java))
            }
        }
        updateStatus()
    }

    private fun isServiceEnabled(): Boolean {
        val enabled = Settings.Secure.getString(
            contentResolver,
            Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ) ?: return false
        val component = "$packageName/${BridgeAccessibilityService::class.java.name}"
        return enabled.split(':').any { it.equals(component, ignoreCase = true) }
    }

    private companion object {
        const val REQ_POST_NOTIFICATIONS = 1001
    }
}
