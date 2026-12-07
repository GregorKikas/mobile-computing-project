package com.heardelock.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Build
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { HearDeLockTheme { AppRoot() } }
    }
}

/** Release: Home, Door sensor, Collect, Experiments, History, Settings. DEBUG build: plus Debug (top-bar icon). */
private val tabs = AppTabs.visible(com.heardelock.BuildConfig.DEBUG)

private fun AppTab.icon(): ImageVector = when (this) {
    AppTab.HOME -> Icons.Filled.Home
    AppTab.DOOR_SENSOR -> AppIcons.Door
    AppTab.COLLECT -> AppIcons.Mic
    AppTab.EXPERIMENTS -> AppIcons.Chart
    AppTab.HISTORY -> AppIcons.History
    AppTab.DEBUG -> Icons.Filled.Build
    AppTab.SETTINGS -> Icons.Filled.Settings
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppRoot() {
    // The destination is saved by NAME, so it can never point at a different screen in the other build variant.
    var saved by rememberSaveable { mutableStateOf(AppTab.HOME.name) }
    var previous by rememberSaveable { mutableStateOf(AppTab.HOME.name) }
    val tab = AppTabs.restore(saved, com.heardelock.BuildConfig.DEBUG)
    fun open(t: AppTab) { if (t in tabs) { if (t != tab) previous = tab.name; saved = t.name } }
    val onTopLevel = tab in AppTabs.bottomBar
    // Back: from Settings / Debug to the previous screen, from another main screen to Home.
    BackHandler(enabled = tab != AppTab.HOME) { if (onTopLevel) saved = AppTab.HOME.name else saved = AppTabs.restore(previous, com.heardelock.BuildConfig.DEBUG).name }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = { Text(if (tab == AppTab.HOME) "HearDeLock" else tab.label, style = MaterialTheme.typography.titleLarge) },
                navigationIcon = {
                    if (!onTopLevel) IconButton(onClick = { saved = AppTabs.restore(previous, com.heardelock.BuildConfig.DEBUG).name }) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back")
                    }
                },
                actions = {
                    AppTabs.topBarActions(com.heardelock.BuildConfig.DEBUG).filter { it != tab }.forEach { t ->
                        IconButton(onClick = { open(t) }) { Icon(t.icon(), t.label) }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background,
                    titleContentColor = MaterialTheme.colorScheme.onBackground),
            )
        },
        bottomBar = {
            NavigationBar(containerColor = MaterialTheme.colorScheme.surface, tonalElevation = 0.dp) {
                AppTabs.bottomBar.forEach { t ->
                    NavigationBarItem(selected = tab == t, onClick = { open(t) }, icon = { Icon(t.icon(), null) },
                        label = { Text(t.label, style = MaterialTheme.typography.labelSmall, maxLines = 1, softWrap = false) },
                        colors = NavigationBarItemDefaults.colors(indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                            selectedIconColor = MaterialTheme.colorScheme.onPrimaryContainer, selectedTextColor = MaterialTheme.colorScheme.primary))
                }
            }
        },
    ) { inner ->
        Box(Modifier.fillMaxSize().padding(inner)) {
            when (tab) {
                AppTab.HOME -> HomeScreen(onOpen = { open(it) })
                AppTab.DOOR_SENSOR -> DoorSensorScreen()
                AppTab.COLLECT -> DataCollectionScreen()
                AppTab.EXPERIMENTS -> ExperimentsScreen()
                AppTab.HISTORY -> HistoryScreen()
                AppTab.DEBUG -> DebugScreen()      // reachable only when BuildConfig.DEBUG (see AppTabs.visible)
                AppTab.SETTINGS -> SettingsScreen()
            }
        }
    }
}

