package com.heardelock.shadow

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * OPT-IN: re-summarises a shadow log exported from the phone with the current report code.
 *   HEARDELOCK_SHADOW_LOG="<path>/shadow_log.csv" gradlew testDebugUnitTest --tests '*ShadowLogReportTest*'
 * Writes build/shadow_log_report.md.
 */
class ShadowLogReportTest {
    @Test fun resummariseExportedLog() {
        val path = System.getenv("HEARDELOCK_SHADOW_LOG")
        assumeTrue("HEARDELOCK_SHADOW_LOG not set", !path.isNullOrBlank())
        val md = ShadowReport.summarize(ShadowRow.parseCsv(File(path!!).readText())).markdown
        File("build/shadow_log_report.md").writeText(md)
        println(md)
    }
}
