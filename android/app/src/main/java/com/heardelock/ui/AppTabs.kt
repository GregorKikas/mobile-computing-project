package com.heardelock.ui

/**
 * The app's destinations. The production (release) build has six: five in the bottom navigation bar (Home, Door sensor,
 * Collect, Experiments, History) and Settings behind the top-right settings icon. The developer Debug screen
 * (DebugScreen: live states, diagnostic log, inference micro-benchmark) exists only in the DEBUG build
 * (com.heardelock.debug, BuildConfig.DEBUG), reachable from a top-bar icon. Pure Kotlin so the rules are unit-tested.
 */
enum class AppTab(val label: String) {
    HOME("Home"), DOOR_SENSOR("Door sensor"), COLLECT("Collect"), EXPERIMENTS("Experiments"),
    HISTORY("History"), DEBUG("Debug"), SETTINGS("Settings");
}

object AppTabs {
    /** Every destination of this build, in order (Debug only in the DEBUG build). */
    fun visible(debugBuild: Boolean): List<AppTab> = AppTab.entries.filter { debugBuild || it != AppTab.DEBUG }

    /** Bottom navigation bar: the five main destinations, identical in both builds. */
    val bottomBar: List<AppTab> = listOf(AppTab.HOME, AppTab.DOOR_SENSOR, AppTab.COLLECT, AppTab.EXPERIMENTS, AppTab.HISTORY)

    /** Top-bar icons: Settings (both builds) and Debug (DEBUG build only). */
    fun topBarActions(debugBuild: Boolean): List<AppTab> = visible(debugBuild).filter { it !in bottomBar }

    /** The destination to show for a saved name: unknown or not available in this build (e.g. DEBUG in a release build) → Home. */
    fun restore(saved: String?, debugBuild: Boolean): AppTab =
        visible(debugBuild).firstOrNull { it.name == saved } ?: AppTab.HOME
}
