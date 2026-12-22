package com.jaato.a11ybridge.transport

import okio.ByteString

/**
 * In-app transport, replacing android-bridge's WsClient in the Mali engine app: the protocol's
 * frames (PROTOCOL §2: JSON text, binary blobs) go to and from this app's own page (jaato in
 * Pyodide, com.jaato.maliengine.MainActivity's WebView) through its MaliBridge JavaScript interface. There is no
 * socket, so nothing outside this process can reach the bridge.
 *
 * Same shape and semantics as WsClient: [start] / [stop] follow the operator's
 * CONNECT/DISCONNECT desire; the [Listener] hears [Listener.onConnected] when the page attaches
 * (the service then resets the session and sends `hello`), every text frame the page sends,
 * and [Listener.onDisconnected] when the page goes away (no daemon state survives that, as with
 * a dropped socket). A frame sent with no page attached is dropped and reported (false), as
 * WsClient did with no open socket.
 */
class LocalChannel(private val listener: Listener) {
    interface Listener {
        fun onConnected()
        fun onText(frame: String)
        fun onDisconnected(reason: String)
    }

    /** The page side (implemented by com.jaato.maliengine.MainActivity): delivers frames to the page's worker. */
    interface Page {
        fun deliverText(frame: String)
        fun deliverBinary(bytes: ByteArray)
    }

    @Volatile private var running = false

    fun start() {
        if (running) return
        running = true
        channel = this
        if (page != null) listener.onConnected()
    }

    /** Optionally send a final `bye`, then stop hearing the page. */
    fun stop(byeFrame: String? = null) {
        byeFrame?.let { sendText(it) }
        running = false
        if (channel === this) channel = null
    }

    /** Returns false if no page is attached (frame dropped). */
    fun sendText(frame: String): Boolean {
        val p = page ?: return false
        if (!running) return false
        p.deliverText(frame)
        return true
    }

    fun sendBinary(bytes: ByteString): Boolean {
        val p = page ?: return false
        if (!running) return false
        p.deliverBinary(bytes.toByteArray())
        return true
    }

    val isConnected: Boolean get() = running && page != null

    companion object {
        @Volatile private var page: Page? = null
        @Volatile private var channel: LocalChannel? = null

        /** The page attached (MaliBridge.connect): the service resets its session and says hello. */
        @JvmStatic fun attachPage(p: Page) {
            page = p
            channel?.let { if (it.running) it.listener.onConnected() }
        }

        /** The page went away (closed, reloaded, MaliBridge.disconnect). */
        @JvmStatic fun detachPage(p: Page, reason: String) {
            if (page !== p) return
            page = null
            channel?.let { if (it.running) it.listener.onDisconnected(reason) }
        }

        /** A text frame from the page (MaliBridge.send). Dropped when no service is listening. */
        @JvmStatic fun fromPage(p: Page, frame: String): Boolean {
            if (page !== p) return false
            val c = channel ?: return false
            if (!c.running) return false
            c.listener.onText(frame)
            return true
        }
    }
}
