package com.heardelock.shadow

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Local storage of the shadow log: filesDir/shadow/shadow_log.csv (private app storage, appended on one background
 * thread). Contains only sensor features and timestamps — never audio. Export = ZIP with the CSV and a report.
 */
class ShadowLogStore(private val context: Context) {
    private val dir get() = File(context.filesDir, "shadow").apply { mkdirs() }
    val file get() = File(dir, "shadow_log.csv")
    private val io = Executors.newSingleThreadExecutor { Thread(it, "heardelock-shadow-log") }

    /** The monitor of the current monitoring session, if shadow logging is running (set by MonitoringEngine). */
    @Volatile var active: ShadowMonitor? = null
    private val _rows = MutableStateFlow(0)
    /** Number of rows written in this process (UI refresh hint). */
    val rowsWritten: StateFlow<Int> = _rows

    fun append(r: ShadowRow) = io.execute {
        runCatching {
            val f = file
            if (!f.exists() || f.length() == 0L) f.writeText(ShadowRow.HEADER + "\n")
            f.appendText(r.toCsv() + "\n")
            _rows.value = _rows.value + 1
        }
    }

    fun rows(): List<ShadowRow> = runCatching { ShadowRow.parseCsv(file.readText()) }.getOrDefault(emptyList())

    fun report(): String = ShadowReport.summarize(rows()).markdown

    fun export(): File {
        val out = File(context.getExternalFilesDir(null) ?: context.filesDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val zip = File(out, "shadow_$stamp.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { z ->
            z.putNextEntry(ZipEntry("shadow_$stamp/shadow_log.csv")); if (file.exists()) file.inputStream().use { it.copyTo(z) }; z.closeEntry()
            z.putNextEntry(ZipEntry("shadow_$stamp/shadow_report.md")); z.write(report().toByteArray()); z.closeEntry()
        }
        return zip
    }

    fun clear() = io.execute { runCatching { file.delete() }; _rows.value = _rows.value + 1 }
}
