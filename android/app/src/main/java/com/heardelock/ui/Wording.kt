package com.heardelock.ui

/**
 * Display-only rewording of texts SAVED by older app versions (History event details, the last applied calibration
 * summary): "door-frame crossing" / "door frame?" / "step-crossing" become "magnetic doorway crossing". The stored
 * records are never changed, and internal identifiers (event types, MAGNETIC_FRAME, JSON keys) are not touched.
 * The app does not claim that the magnetic disturbance comes from the door frame.
 */
object Wording {
    private val rules = listOf(
        Regex("""\(door frame\?\)""", RegexOption.IGNORE_CASE) to "(possible magnetic doorway crossing)",
        Regex("""door-frame crossing""", RegexOption.IGNORE_CASE) to "magnetic doorway crossing",
        Regex("""step-crossing:""", RegexOption.IGNORE_CASE) to "magnetic doorway crossing:",
    )

    fun legacy(text: String): String = rules.fold(text) { acc, (re, repl) ->
        re.replace(acc) { m -> if (m.value.any { it.isLetter() } && m.value == m.value.uppercase()) repl.uppercase() else repl }
    }
}
