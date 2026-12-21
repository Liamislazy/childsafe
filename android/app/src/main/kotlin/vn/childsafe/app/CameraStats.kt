package vn.childsafe.app

import android.util.Log
import org.json.JSONObject

/**
 * Live-camera timing for measuring a phone used as the camera (e.g. POCO X7 Pro).
 * Numbers only, never images. Every [WINDOW_MS] one JSON line goes to logcat under [TAG]
 * (read with `adb logcat -s ChildSafeStats`); a session summary is logged when the camera stops.
 *
 *  - total_ms: frame arrival in the analyzer to result (bitmap conversion, rotation, models, rules)
 *  - engine_ms: the vision engine alone (models + rules)
 *  - camera_to_analyzer_ms: sensor timestamp to analyzer arrival, only when the camera reports
 *    timestamps in the elapsed-realtime clock (otherwise left out)
 *  - fps: analyzed frames per second (frames dropped by KEEP_ONLY_LATEST are not counted)
 *  - over_250ms: frames slower than the 250 ms the alert rules accept
 */
/** Camera without pairing: nothing leaves the phone; the error text is the status line shown. */
object MeasureOnlySink : CameraEventSink {
    override val error = "Chưa ghép đôi: chỉ phân tích và đo tốc độ trên máy này, KHÔNG gửi cảnh báo"
    override fun submit(state: JSONObject, captured: Long, alert: Boolean) {}
    override fun close() {}
}

object CameraStats {
    const val TAG = "ChildSafeStats"
    private const val WINDOW_MS = 10_000L
    private const val SESSION_CAP = 20_000

    private class Series {
        val total = ArrayList<Long>(); val engine = ArrayList<Long>(); val queue = ArrayList<Long>()
        var over = 0; var start = 0L; var last = 0L
        fun clear() { total.clear(); engine.clear(); queue.clear(); over = 0; start = 0; last = 0 }
    }
    private val window = Series()
    private val session = Series()
    private var backend = ""

    @Synchronized fun reset() { window.clear(); session.clear() }

    @Synchronized fun add(arrived: Long, engineMs: Long, totalMs: Long, queueMs: Long?, backendName: String) {
        backend = backendName
        for (s in listOf(window, session)) {
            if (s === session && s.total.size >= SESSION_CAP) continue
            if (s.start == 0L) s.start = arrived
            s.last = arrived
            s.total.add(totalMs); s.engine.add(engineMs); queueMs?.let { s.queue.add(it) }
            if (totalMs > 250) s.over++
        }
        if (arrived - window.start >= WINDOW_MS) {
            Log.i(TAG, summary(window, "window").toString())
            window.clear()
        }
    }

    /** Logs and returns the whole session's summary (call when the camera stops). */
    @Synchronized fun finish(): JSONObject? {
        if (session.total.isEmpty()) return null
        val out = summary(session, "session")
        Log.i(TAG, out.toString())
        reset()
        return out
    }

    private fun summary(s: Series, kind: String): JSONObject {
        val seconds = (s.last - s.start).coerceAtLeast(1) / 1000.0
        return JSONObject().put("kind", kind).put("backend", backend).put("frames", s.total.size)
            .put("seconds", Math.round(seconds * 10) / 10.0)
            .put("fps", if (s.total.size > 1) Math.round((s.total.size - 1) / seconds * 10) / 10.0 else 0.0)
            .put("total_ms", stats(s.total)).put("engine_ms", stats(s.engine))
            .put("camera_to_analyzer_ms", if (s.queue.isEmpty()) JSONObject.NULL else stats(s.queue))
            .put("over_250ms", s.over)
    }

    private fun stats(values: List<Long>): JSONObject {
        val sorted = values.sorted()
        fun pct(p: Double) = sorted[((sorted.size - 1) * p).toInt()]
        return JSONObject().put("p50", pct(.5)).put("p90", pct(.9)).put("p95", pct(.95)).put("max", sorted.last())
    }
}
