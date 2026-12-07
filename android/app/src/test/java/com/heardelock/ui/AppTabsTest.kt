package com.heardelock.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Release shows the six production tabs; the DEBUG build (com.heardelock.debug) adds the developer Debug tab. */
class AppTabsTest {
    @Test fun releaseBuildHasExactlyTheSixProductionTabs() {
        assertEquals(listOf("Home", "Door sensor", "Collect", "Experiments", "History", "Settings"), AppTabs.visible(false).map { it.label })
        assertFalse(AppTab.DEBUG in AppTabs.visible(false))
    }

    @Test fun debugBuildKeepsTheDebugTabBeforeSettings() {
        assertEquals(listOf("Home", "Door sensor", "Collect", "Experiments", "History", "Debug", "Settings"), AppTabs.visible(true).map { it.label })
    }

    @Test fun bottomBarHasTheFiveMainDestinationsAndSettingsIsATopBarAction() {
        assertEquals(listOf("Home", "Door sensor", "Collect", "Experiments", "History"), AppTabs.bottomBar.map { it.label })
        assertEquals(listOf(AppTab.SETTINGS), AppTabs.topBarActions(false))                  // release: no Debug anywhere
        assertEquals(listOf(AppTab.DEBUG, AppTab.SETTINGS), AppTabs.topBarActions(true))     // DEBUG build keeps Debug
        // every destination of a build is reachable from the bottom bar or a top-bar action
        for (debug in listOf(false, true)) assertEquals(AppTabs.visible(debug).toSet(), (AppTabs.bottomBar + AppTabs.topBarActions(debug)).toSet())
    }

    @Test fun selectedTabsAreRestoredByNameAndNeverPointAtAHiddenTab() {
        for (debug in listOf(false, true)) {
            val tabs = AppTabs.visible(debug)
            // every visible tab round-trips through its saved name, and its index is its position in this build's row
            tabs.forEachIndexed { i, t -> assertEquals(t, AppTabs.restore(t.name, debug)); assertEquals(i, tabs.indexOf(AppTabs.restore(t.name, debug))) }
            assertEquals(AppTab.HOME, AppTabs.restore(null, debug))
            assertEquals(AppTab.HOME, AppTabs.restore("garbage", debug))
            // Home's calibration prompt opens position 1: Door sensor in both variants
            assertEquals(AppTab.DOOR_SENSOR, tabs[1])
        }
        assertEquals(AppTab.HOME, AppTabs.restore("DEBUG", debugBuild = false))
        assertEquals(AppTab.DEBUG, AppTabs.restore("DEBUG", debugBuild = true))
    }

    @Test fun navigationIsDrivenByTheBuildTypeAndTheDebugScreenIsKept() {
        val main = File("src/main/java/com/heardelock/ui")
        val activity = File(main, "MainActivity.kt").readText()
        assertTrue(activity.contains("AppTabs.visible(com.heardelock.BuildConfig.DEBUG)"))
        assertTrue(activity.contains("AppTab.DEBUG -> DebugScreen()"))
        assertTrue("DebugScreen.kt is kept", File(main, "DebugScreen.kt").exists())
    }
}
