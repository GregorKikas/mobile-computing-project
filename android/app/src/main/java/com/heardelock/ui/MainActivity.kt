package com.heardelock.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ScrollableTabRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { HearDeLockTheme { AppRoot() } }
    }
}

private val tabs = listOf("Home", "Door sensor", "Collect", "Experiments", "History", "Debug", "Settings")

@Composable
fun AppRoot() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    Surface(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().safeDrawingPadding()) {
            ScrollableTabRow(selectedTabIndex = tab, edgePadding = 0.dp) {
                tabs.forEachIndexed { i, t -> Tab(selected = tab == i, onClick = { tab = i }, text = { Text(t) }) }
            }
            Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
                when (tab) {
                    0 -> HomeScreen(onOpenTab = { tab = it })
                    1 -> DoorSensorScreen()
                    2 -> DataCollectionScreen()
                    3 -> ExperimentsScreen()
                    4 -> HistoryScreen()
                    5 -> DebugScreen()
                    6 -> SettingsScreen()
                }
            }
        }
    }
}

@Composable
fun HearDeLockTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val scheme = if (dark) darkColorScheme(primary = Color(0xFF7FC8DE), secondary = Color(0xFFB5CAD3))
    else lightColorScheme(primary = Color(0xFF1F4E5F), secondary = Color(0xFF4B6370))
    MaterialTheme(colorScheme = scheme, content = content)
}
