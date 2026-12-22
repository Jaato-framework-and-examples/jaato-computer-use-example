package com.jaato.a11ybridge.state

import android.content.Context
import android.content.SharedPreferences
import java.util.UUID

/**
 * Operator settings: the CONNECT/DISCONNECT desire and the device identity. (Copied from
 * android-bridge into the Mali engine app, where the controller is the app's own page: the
 * daemon endpoint and token are gone.)
 */
object Prefs {
    private const val NAME = "jaato_a11y_bridge"
    private const val KEY_DEVICE_ID = "device_id"
    private const val KEY_CONNECT_DESIRED = "connect_desired"

    private fun sp(ctx: Context): SharedPreferences =
        ctx.getSharedPreferences(NAME, Context.MODE_PRIVATE)

    /**
     * Whether the operator wants the bridge connected. Defaults to true (auto-connect when the
     * service is enabled + configured); a manual DISCONNECT persists as a kill switch until CONNECT.
     */
    fun connectDesired(ctx: Context): Boolean = sp(ctx).getBoolean(KEY_CONNECT_DESIRED, true)

    fun setConnectDesired(ctx: Context, desired: Boolean) {
        sp(ctx).edit().putBoolean(KEY_CONNECT_DESIRED, desired).apply()
    }

    /** Stable device identity, generated once and persisted (device-bound, not hardcoded). */
    fun deviceId(ctx: Context): String {
        val prefs = sp(ctx)
        prefs.getString(KEY_DEVICE_ID, null)?.let { return it }
        val id = UUID.randomUUID().toString()
        prefs.edit().putString(KEY_DEVICE_ID, id).apply()
        return id
    }
}
