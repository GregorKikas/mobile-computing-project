plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.google.devtools.ksp")
}

android {
    namespace = "com.heardelock"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.heardelock"
        minSdk = 34
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        manifestPlaceholders["appLabel"] = "HearDeLock"
    }

    buildTypes {
        // Debug / benchmark build: its own application id, so it installs ALONGSIDE the production (release) app and
        // can never replace it or touch its data (separate private and external storage).
        debug {
            applicationIdSuffix = ".debug"
            manifestPlaceholders["appLabel"] = "HearDeLock DEBUG"
        }
        release {
            isMinifyEnabled = false
            // Signed with the debug key so the release APK is installable for the demo.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true; buildConfig = true }
    androidResources { noCompress += listOf("tflite", "bin") }
    // EXPERIMENT assets (git-ignored): FP32/INT8 evaluation models, evaluation JSON and the held-out test windows
    // written by ml/src/export/export_experiment.py. Used only by the Experiments screen, never by monitoring.
    sourceSets {
        getByName("main") { assets.srcDirs("src/main/assets", "experiment-assets") }
        // DEBUG-only benchmark assets (git-ignored; ml/src/export/export_benchmark.py): override assets/experiments/
        // with the monitoring model's FP32/INT8 pair and identical test windows for ExperimentBenchmarkTest.
        getByName("debug") { assets.srcDirs("benchmark-assets") }
    }
    testOptions { unitTests.isReturnDefaultValues = true }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.09.00")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.17.0")
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-service:2.9.4")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    implementation("androidx.room:room-runtime:2.6.1")
    implementation("androidx.room:room-ktx:2.6.1")
    ksp("androidx.room:room-compiler:2.6.1")

    // LiteRT (TensorFlow Lite) runtime, 16 KB page-size aligned; same org.tensorflow.lite.Interpreter API
    implementation("com.google.ai.edge.litert:litert:1.4.0")
    // 16 KB-aligned native lib for Compose path rendering (older version pulled in by the BOM is not)
    implementation("androidx.graphics:graphics-path:1.0.1")

    debugImplementation("androidx.compose.ui:ui-tooling")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
