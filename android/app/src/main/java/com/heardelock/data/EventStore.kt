package com.heardelock.data

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import kotlinx.coroutines.flow.Flow

@Entity(tableName = "events")
data class EventEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val timestampMs: Long,          // wall clock
    val type: String,               // LoggedEventType name
    val title: String,
    val detail: String,
    val episodeKind: String?,       // DEPARTURE / ARRIVAL
    val confidence: Float?,
    val probabilitiesJson: String?, // {"lock":0.9,...}
    val contextJson: String?,       // sensor strategy, Wi-Fi, magnetic field ... (events before 2026-12-07 may also hold walking / pressure)
)

@Dao
interface EventDao {
    @Insert suspend fun insert(e: EventEntity): Long
    @Query("SELECT * FROM events ORDER BY timestampMs DESC LIMIT 500") fun observeAll(): Flow<List<EventEntity>>
    @Query("SELECT * FROM events ORDER BY timestampMs DESC") suspend fun all(): List<EventEntity>
    @Query("DELETE FROM events") suspend fun clear()
}

@Database(entities = [EventEntity::class], version = 1, exportSchema = false)
abstract class AppDatabase : RoomDatabase() {
    abstract fun events(): EventDao

    companion object {
        fun create(context: Context) = Room.databaseBuilder(context, AppDatabase::class.java, "heardelock.db").build()
    }
}
