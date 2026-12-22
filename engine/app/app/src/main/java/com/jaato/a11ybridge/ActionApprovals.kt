package com.jaato.a11ybridge

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.graphics.drawable.Icon
import android.provider.Settings
import com.jaato.maliengine.R

/**
 * (Mali engine app, not in android-bridge.) The operator's approval for one ACTION the on-device
 * model wants to take (the controller's approval policy: sending, paying, deleting, …), asked the
 * way the bridge asks for app consent: the centre-screen [ConsentOverlay] card when the
 * draw-over-apps grant is present, else a heads-up notification whose Allow/Deny actions come back
 * through [ConsentReceiver]. One question at a time; each has an id, and only the answer for the
 * open id counts. [cancel] withdraws a question nobody answered (the controller's timeout).
 */
object ActionApprovals {
    private const val CHANNEL_ID = "action_approval"
    private const val NOTIF_ID = 1003

    private val lock = Any()
    private var openId = -1
    private var onDecision: ((Boolean) -> Unit)? = null
    private var overlay: ConsentOverlay? = null

    fun ask(ctx: Context, id: Int, summary: String, reason: String, decide: (Boolean) -> Unit) {
        synchronized(lock) {
            openId = id
            onDecision = decide
        }
        if (Settings.canDrawOverlays(ctx)) {
            val o = overlay ?: ConsentOverlay(ctx.applicationContext).also { overlay = it }
            o.showQuestion("Approve this action?", "The on-device model wants to:", "$summary\n\n($reason)",
                onAllow = { answer(ctx, id, true) }, onDeny = { answer(ctx, id, false) })
        } else {
            notify(ctx, id, summary, reason)
        }
    }

    /** Whether a question is waiting for the operator (gestures are refused meanwhile). */
    fun isOpen(): Boolean = synchronized(lock) { openId >= 0 }

    /** The operator's answer to question [id]; ignored unless it is the open one. */
    fun answer(ctx: Context, id: Int, allow: Boolean) {
        val decide = synchronized(lock) {
            if (id != openId) return
            openId = -1
            onDecision.also { onDecision = null }
        }
        dismiss(ctx)
        decide?.invoke(allow)
    }

    /** Withdraw question [id] without an answer (it timed out on the controller's side). */
    fun cancel(ctx: Context, id: Int) {
        synchronized(lock) {
            if (id != openId) return
            openId = -1
            onDecision = null
        }
        dismiss(ctx)
    }

    private fun dismiss(ctx: Context) {
        overlay?.hide()
        ctx.getSystemService(NotificationManager::class.java)?.cancel(NOTIF_ID)
    }

    private fun notify(ctx: Context, id: Int, summary: String, reason: String) {
        val nm = ctx.getSystemService(NotificationManager::class.java) ?: return
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Action approvals", NotificationManager.IMPORTANCE_HIGH)
                .apply { description = "Asks before the on-device model takes a sensitive action." })
        val text = "$summary ($reason)"
        val notif = Notification.Builder(ctx, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_bridge)
            .setContentTitle("Approve this action?")
            .setContentText(text)
            .setStyle(Notification.BigTextStyle().bigText(text))
            .setCategory(Notification.CATEGORY_CALL)
            .setOngoing(true)
            .addAction(action(ctx, ConsentReceiver.ACTION_APPROVE_ACTION, id, "Allow"))
            .addAction(action(ctx, ConsentReceiver.ACTION_REFUSE_ACTION, id, "Deny"))
            .build()
        nm.notify(NOTIF_ID, notif)
    }

    private fun action(ctx: Context, action: String, id: Int, title: String): Notification.Action {
        val intent = Intent(ctx, ConsentReceiver::class.java).apply {
            this.action = action
            putExtra(ConsentReceiver.EXTRA_APPROVAL_ID, id)
        }
        val code = 100000 + id * 2 + if (action == ConsentReceiver.ACTION_APPROVE_ACTION) 0 else 1
        val pi = PendingIntent.getBroadcast(ctx, code, intent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        return Notification.Action.Builder(Icon.createWithResource(ctx, R.drawable.ic_stat_bridge), title, pi).build()
    }
}
