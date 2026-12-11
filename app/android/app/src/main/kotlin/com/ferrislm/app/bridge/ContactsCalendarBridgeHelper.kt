package com.ferrislm.app.bridge

import android.Manifest
import android.content.ContentProviderOperation
import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.database.Cursor
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.provider.CalendarContract
import android.provider.ContactsContract
import android.util.Log
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneId
import java.time.ZonedDateTime
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Typed outcome for Android Contacts and Calendar ContentProvider operations.
 */
sealed class ProviderBridgeResult<out T> {
    data class Success<T>(val value: T) : ProviderBridgeResult<T>()
    data class Failure(val code: String, val message: String) : ProviderBridgeResult<Nothing>()
}

/**
 * Off-main-thread Android `CalendarContract` and `ContactsContract` bridge helper.
 *
 * Keeps `HostDeviceBridgePlugin.kt` and `HostDeviceBridgeHelper.kt` concise while providing:
 * - `CalendarContract.Instances` queries (recurring + overlapping events, `DELETED != 1`, `DTEND == 0` guard)
 * - Writable primary calendar discovery + `DESCRIPTION`, `Attendees`, and `Reminders` writes
 * - Multi-table `Contacts` + `Phone` + `Email` + `Organization` + `Note` + `Event(BIRTHDAY)` aggregation
 * - Batch `ContentProviderOperation` `contacts_create` writes guarded by `WRITE_CONTACTS`
 */
object ContactsCalendarBridgeHelper {
    private const val LOG_TAG = "ContactsCalBridge"
    const val ERROR_PERMISSION_DENIED = "PERMISSION_DENIED"
    const val ERROR_INVALID_ARGS = "INVALID_ARGS"
    const val ERROR_CALENDAR_UNAVAILABLE = "CALENDAR_UNAVAILABLE"
    const val ERROR_PROVIDER_FAILED = "PROVIDER_FAILED"

    private const val DEFAULT_QUERY_LIMIT = 50
    private const val MAX_QUERY_LIMIT = 250
    private const val DEFAULT_CALENDAR_PAST_WINDOW_MS = 24L * 60L * 60L * 1000L
    private const val DEFAULT_CALENDAR_FUTURE_WINDOW_MS = 7L * 24L * 60L * 60L * 1000L
    private const val DEFAULT_EVENT_DURATION_MS = 60L * 60L * 1000L
    private const val FULL_DAY_DURATION_MS = 24L * 60L * 60L * 1000L
    private const val SQL_IN_CHUNK_SIZE = 100
    private const val WORKER_THREAD_NAME = "FerrislmContactsCalendarIo"

    private val ioExecutor: ExecutorService =
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, WORKER_THREAD_NAME).apply { isDaemon = true }
        }
    private val mainHandler = Handler(Looper.getMainLooper())

    private data class AggregatedContact(
        val contactId: String,
        var displayName: String,
        val phoneNumbers: LinkedHashSet<String> = linkedSetOf(),
        val emails: LinkedHashSet<String> = linkedSetOf(),
        var organization: String? = null,
        val notes: MutableList<String> = mutableListOf(),
        var birthday: String? = null
    )

    /**
     * Parses an ISO-8601 timestamp (`Instant`, `OffsetDateTime`, `ZonedDateTime`,
     * `LocalDateTime`, or `LocalDate`) into epoch milliseconds, returning `null` if invalid.
     */
    fun parseIsoToEpochMillis(iso: String?, isEndOfDay: Boolean = false): Long? {
        val trimmed = iso?.trim() ?: return null
        if (trimmed.isEmpty()) {
            return null
        }
        runCatching { Instant.parse(trimmed).toEpochMilli() }.getOrNull()?.let { return it }
        runCatching { OffsetDateTime.parse(trimmed).toInstant().toEpochMilli() }
            .getOrNull()?.let { return it }
        runCatching { ZonedDateTime.parse(trimmed).toInstant().toEpochMilli() }
            .getOrNull()?.let { return it }
        runCatching {
            LocalDateTime.parse(trimmed).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
        }.getOrNull()?.let { return it }
        runCatching {
            val localDate = LocalDate.parse(trimmed)
            val zoned = if (isEndOfDay) {
                localDate.atTime(23, 59, 59, 999_000_000).atZone(ZoneId.systemDefault())
            } else {
                localDate.atStartOfDay(ZoneId.systemDefault())
            }
            zoned.toInstant().toEpochMilli()
        }.getOrNull()?.let { return it }
        return null
    }

    /** Escapes SQLite `LIKE` wildcard characters (`\`, `%`, `_`) for use with `ESCAPE '\'`. */
    fun escapeLikePattern(raw: String): String {
        val sb = StringBuilder(raw.length + 8)
        for (ch in raw) {
            if (ch == '\\' || ch == '%' || ch == '_') {
                sb.append('\\')
            }
            sb.append(ch)
        }
        return sb.toString()
    }

    fun queryCalendarAsync(
        ctx: Context,
        startIso: String?,
        endIso: String?,
        query: String?,
        calendarName: String?,
        limit: Int?,
        onComplete: (ProviderBridgeResult<List<Map<String, Any>>>) -> Unit
    ) {
        val appCtx = ctx.applicationContext ?: ctx
        ioExecutor.execute {
            val outcome = queryCalendar(appCtx, startIso, endIso, query, calendarName, limit)
            mainHandler.post { onComplete(outcome) }
        }
    }

    fun createCalendarEventAsync(
        ctx: Context,
        title: String?,
        startIso: String?,
        endIso: String?,
        location: String?,
        notes: String?,
        attendees: List<String>,
        reminderMinutes: Int?,
        onComplete: (ProviderBridgeResult<Map<String, Any>>) -> Unit
    ) {
        val appCtx = ctx.applicationContext ?: ctx
        ioExecutor.execute {
            val outcome = createCalendarEvent(
                ctx = appCtx,
                title = title,
                startIso = startIso,
                endIso = endIso,
                location = location,
                notes = notes,
                attendees = attendees,
                reminderMinutes = reminderMinutes
            )
            mainHandler.post { onComplete(outcome) }
        }
    }

    fun searchContactsAsync(
        ctx: Context,
        query: String,
        organizationFilter: String?,
        limit: Int?,
        offset: Int?,
        onComplete: (ProviderBridgeResult<List<Map<String, Any>>>) -> Unit
    ) {
        val appCtx = ctx.applicationContext ?: ctx
        ioExecutor.execute {
            val outcome = searchContacts(appCtx, query, organizationFilter, limit, offset)
            mainHandler.post { onComplete(outcome) }
        }
    }

    fun createContactAsync(
        ctx: Context,
        displayName: String?,
        phone: String?,
        email: String?,
        organization: String?,
        note: String?,
        onComplete: (ProviderBridgeResult<Map<String, Any>>) -> Unit
    ) {
        val appCtx = ctx.applicationContext ?: ctx
        ioExecutor.execute {
            val outcome = createContact(appCtx, displayName, phone, email, organization, note)
            mainHandler.post { onComplete(outcome) }
        }
    }

    fun queryCalendar(
        ctx: Context,
        startIso: String?,
        endIso: String?,
        query: String?,
        calendarName: String? = null,
        limit: Int? = null
    ): ProviderBridgeResult<List<Map<String, Any>>> {
        if (ctx.checkSelfPermission(Manifest.permission.READ_CALENDAR) != PackageManager.PERMISSION_GRANTED) {
            return ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "READ_CALENDAR permission is required to query Android calendar events"
            )
        }

        val now = System.currentTimeMillis()
        val trimmedStart = startIso?.trim().orEmpty()
        val trimmedEnd = endIso?.trim().orEmpty()
        val startMillis = if (trimmedStart.isEmpty()) {
            now - DEFAULT_CALENDAR_PAST_WINDOW_MS
        } else {
            parseIsoToEpochMillis(trimmedStart, isEndOfDay = false)
                ?: return ProviderBridgeResult.Failure(
                    ERROR_INVALID_ARGS,
                    "Invalid start_iso / start_time_iso timestamp: '$trimmedStart'"
                )
        }
        val endMillis = if (trimmedEnd.isEmpty()) {
            now + DEFAULT_CALENDAR_FUTURE_WINDOW_MS
        } else {
            parseIsoToEpochMillis(trimmedEnd, isEndOfDay = true)
                ?: return ProviderBridgeResult.Failure(
                    ERROR_INVALID_ARGS,
                    "Invalid end_iso / end_time_iso timestamp: '$trimmedEnd'"
                )
        }
        if (endMillis < startMillis) {
            return ProviderBridgeResult.Failure(
                ERROR_INVALID_ARGS,
                "end_iso ($trimmedEnd) must not be earlier than start_iso ($trimmedStart)"
            )
        }
        val boundedLimit = (limit ?: DEFAULT_QUERY_LIMIT).coerceIn(1, MAX_QUERY_LIMIT)

        val uriBuilder = CalendarContract.Instances.CONTENT_URI.buildUpon()
        ContentUris.appendId(uriBuilder, startMillis)
        ContentUris.appendId(uriBuilder, endMillis)
        val instancesUri = uriBuilder.build()

        val projection = arrayOf(
            CalendarContract.Instances.EVENT_ID,
            CalendarContract.Instances.TITLE,
            CalendarContract.Instances.EVENT_LOCATION,
            CalendarContract.Instances.DESCRIPTION,
            CalendarContract.Instances.BEGIN,
            CalendarContract.Instances.END,
            CalendarContract.Instances.DTSTART,
            CalendarContract.Instances.DTEND,
            CalendarContract.Instances.ALL_DAY,
            CalendarContract.Calendars.CALENDAR_DISPLAY_NAME
        )

        val selection = StringBuilder("(${CalendarContract.Events.DELETED} IS NULL OR ${CalendarContract.Events.DELETED} != 1)")
        val selectionArgs = mutableListOf<String>()
        val trimmedQuery = query?.trim().orEmpty()
        if (trimmedQuery.isNotEmpty()) {
            val escaped = "%${escapeLikePattern(trimmedQuery)}%"
            selection.append(
                " AND (${CalendarContract.Instances.TITLE} LIKE ? ESCAPE '\\'" +
                    " OR ${CalendarContract.Instances.EVENT_LOCATION} LIKE ? ESCAPE '\\'" +
                    " OR ${CalendarContract.Instances.DESCRIPTION} LIKE ? ESCAPE '\\')"
            )
            selectionArgs.add(escaped)
            selectionArgs.add(escaped)
            selectionArgs.add(escaped)
        }
        val trimmedCalName = calendarName?.trim().orEmpty()
        if (trimmedCalName.isNotEmpty()) {
            val escapedCal = "%${escapeLikePattern(trimmedCalName)}%"
            selection.append(" AND ${CalendarContract.Calendars.CALENDAR_DISPLAY_NAME} LIKE ? ESCAPE '\\'")
            selectionArgs.add(escapedCal)
        }

        val rawRows = mutableListOf<MutableMap<String, Any>>()
        val eventIds = linkedSetOf<Long>()
        try {
            ctx.contentResolver.query(
                instancesUri,
                projection,
                selection.toString(),
                selectionArgs.toTypedArray(),
                "${CalendarContract.Instances.BEGIN} ASC"
            )?.use { cursor ->
                val eventIdIdx = cursor.getColumnIndex(CalendarContract.Instances.EVENT_ID)
                val titleIdx = cursor.getColumnIndex(CalendarContract.Instances.TITLE)
                val locIdx = cursor.getColumnIndex(CalendarContract.Instances.EVENT_LOCATION)
                val descIdx = cursor.getColumnIndex(CalendarContract.Instances.DESCRIPTION)
                val beginIdx = cursor.getColumnIndex(CalendarContract.Instances.BEGIN)
                val endIdx = cursor.getColumnIndex(CalendarContract.Instances.END)
                val dtStartIdx = cursor.getColumnIndex(CalendarContract.Instances.DTSTART)
                val dtEndIdx = cursor.getColumnIndex(CalendarContract.Instances.DTEND)
                val allDayIdx = cursor.getColumnIndex(CalendarContract.Instances.ALL_DAY)
                val calNameIdx = cursor.getColumnIndex(CalendarContract.Calendars.CALENDAR_DISPLAY_NAME)

                while (cursor.moveToNext() && rawRows.size < boundedLimit) {
                    val eventIdLong = if (eventIdIdx >= 0 && !cursor.isNull(eventIdIdx)) {
                        cursor.getLong(eventIdIdx)
                    } else {
                        -1L
                    }
                    val idStr = if (eventIdLong > 0L) {
                        eventIds.add(eventIdLong)
                        eventIdLong.toString()
                    } else {
                        UUID.randomUUID().toString()
                    }
                    val title = if (titleIdx >= 0) cursor.getString(titleIdx)?.ifBlank { "Untitled" } ?: "Untitled" else "Untitled"
                    val loc = if (locIdx >= 0) cursor.getString(locIdx) ?: "" else ""
                    val desc = if (descIdx >= 0) cursor.getString(descIdx) ?: "" else ""
                    val allDay = allDayIdx >= 0 && !cursor.isNull(allDayIdx) && cursor.getInt(allDayIdx) != 0
                    val calDisplay = if (calNameIdx >= 0) cursor.getString(calNameIdx) ?: "" else ""

                    val rawBegin = if (beginIdx >= 0 && !cursor.isNull(beginIdx)) cursor.getLong(beginIdx) else 0L
                    val rawDtStart = if (dtStartIdx >= 0 && !cursor.isNull(dtStartIdx)) cursor.getLong(dtStartIdx) else 0L
                    val effectiveStart = when {
                        rawBegin > 0L -> rawBegin
                        rawDtStart > 0L -> rawDtStart
                        else -> startMillis
                    }

                    val rawEnd = if (endIdx >= 0 && !cursor.isNull(endIdx)) cursor.getLong(endIdx) else 0L
                    val rawDtEnd = if (dtEndIdx >= 0 && !cursor.isNull(dtEndIdx)) cursor.getLong(dtEndIdx) else 0L
                    val effectiveEnd = when {
                        rawEnd > 0L -> rawEnd
                        rawDtEnd > 0L -> rawDtEnd
                        else -> effectiveStart + if (allDay) FULL_DAY_DURATION_MS else DEFAULT_EVENT_DURATION_MS
                    }

                    val evStartIso = Instant.ofEpochMilli(effectiveStart).toString()
                    val evEndIso = Instant.ofEpochMilli(effectiveEnd).toString()

                    val entry = mutableMapOf<String, Any>(
                        "id" to idStr,
                        "event_id" to idStr,
                        "title" to title,
                        "location" to loc,
                        "notes" to desc,
                        "start_iso" to evStartIso,
                        "start_time_iso" to evStartIso,
                        "end_iso" to evEndIso,
                        "end_time_iso" to evEndIso,
                        "calendar_name" to calDisplay,
                        "attendees" to emptyList<String>()
                    )
                    rawRows.add(entry)
                }
            }
        } catch (err: SecurityException) {
            return ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "Calendar provider rejected query due to missing permission: ${err.message}"
            )
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Calendar Instances query failed: ${err.message}", err)
            return ProviderBridgeResult.Failure(
                ERROR_PROVIDER_FAILED,
                "Calendar query failed: ${err.message}"
            )
        }

        if (eventIds.isNotEmpty()) {
            val attendeesByEvent = fetchAttendeesByEventIds(ctx, eventIds)
            for (row in rawRows) {
                val idLong = (row["event_id"] as? String)?.toLongOrNull() ?: continue
                attendeesByEvent[idLong]?.let { row["attendees"] = it }
            }
        }
        return ProviderBridgeResult.Success(rawRows)
    }

    private fun fetchAttendeesByEventIds(
        ctx: Context,
        eventIds: Set<Long>
    ): Map<Long, List<String>> {
        val result = HashMap<Long, MutableList<String>>()
        val projection = arrayOf(
            CalendarContract.Attendees.EVENT_ID,
            CalendarContract.Attendees.ATTENDEE_EMAIL,
            CalendarContract.Attendees.ATTENDEE_NAME
        )
        for (chunk in eventIds.chunked(SQL_IN_CHUNK_SIZE)) {
            val placeholders = chunk.joinToString(",") { "?" }
            val args = chunk.map { it.toString() }.toTypedArray()
            try {
                ctx.contentResolver.query(
                    CalendarContract.Attendees.CONTENT_URI,
                    projection,
                    "${CalendarContract.Attendees.EVENT_ID} IN ($placeholders)",
                    args,
                    null
                )?.use { cursor ->
                    val evIdx = cursor.getColumnIndex(CalendarContract.Attendees.EVENT_ID)
                    val emailIdx = cursor.getColumnIndex(CalendarContract.Attendees.ATTENDEE_EMAIL)
                    val nameIdx = cursor.getColumnIndex(CalendarContract.Attendees.ATTENDEE_NAME)
                    while (cursor.moveToNext()) {
                        if (evIdx < 0 || cursor.isNull(evIdx)) continue
                        val evId = cursor.getLong(evIdx)
                        val email = if (emailIdx >= 0) cursor.getString(emailIdx)?.trim().orEmpty() else ""
                        val name = if (nameIdx >= 0) cursor.getString(nameIdx)?.trim().orEmpty() else ""
                        val value = email.ifEmpty { name }
                        if (value.isNotEmpty()) {
                            result.getOrPut(evId) { mutableListOf() }.add(value)
                        }
                    }
                }
            } catch (err: Exception) {
                Log.w(LOG_TAG, "Skipping attendee batch lookup: ${err.message}")
            }
        }
        return result
    }

    fun createCalendarEvent(
        ctx: Context,
        title: String?,
        startIso: String?,
        endIso: String?,
        location: String?,
        notes: String? = null,
        attendees: List<String> = emptyList(),
        reminderMinutes: Int? = null
    ): ProviderBridgeResult<Map<String, Any>> {
        if (ctx.checkSelfPermission(Manifest.permission.WRITE_CALENDAR) != PackageManager.PERMISSION_GRANTED) {
            return ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "WRITE_CALENDAR permission is required to create Android calendar events"
            )
        }
        val trimmedTitle = title?.trim().orEmpty()
        if (trimmedTitle.isEmpty()) {
            return ProviderBridgeResult.Failure(ERROR_INVALID_ARGS, "Calendar event title is required")
        }
        val trimmedStart = startIso?.trim().orEmpty()
        val trimmedEnd = endIso?.trim().orEmpty()
        if (trimmedStart.isEmpty() || trimmedEnd.isEmpty()) {
            return ProviderBridgeResult.Failure(
                ERROR_INVALID_ARGS,
                "Both start_iso/start_time_iso and end_iso/end_time_iso are required"
            )
        }
        val startMillis = parseIsoToEpochMillis(trimmedStart, isEndOfDay = false)
            ?: return ProviderBridgeResult.Failure(
                ERROR_INVALID_ARGS,
                "Invalid start timestamp: '$trimmedStart'"
            )
        val endMillis = parseIsoToEpochMillis(trimmedEnd, isEndOfDay = true)
            ?: return ProviderBridgeResult.Failure(
                ERROR_INVALID_ARGS,
                "Invalid end timestamp: '$trimmedEnd'"
            )
        if (endMillis < startMillis) {
            return ProviderBridgeResult.Failure(
                ERROR_INVALID_ARGS,
                "Event end timestamp ($trimmedEnd) must not be before start timestamp ($trimmedStart)"
            )
        }

        val targetCalendarId = resolveWritablePrimaryCalendarId(ctx)
            ?: return ProviderBridgeResult.Failure(
                ERROR_CALENDAR_UNAVAILABLE,
                "No writable visible Android calendar account found on this device"
            )

        val cleanLocation = location?.trim().orEmpty()
        val cleanNotes = notes?.trim().orEmpty()
        val cleanAttendees = attendees.map { it.trim() }.filter { it.isNotEmpty() }.distinct()

        return try {
            val values = ContentValues().apply {
                put(CalendarContract.Events.CALENDAR_ID, targetCalendarId)
                put(CalendarContract.Events.TITLE, trimmedTitle)
                if (cleanLocation.isNotEmpty()) {
                    put(CalendarContract.Events.EVENT_LOCATION, cleanLocation)
                }
                if (cleanNotes.isNotEmpty()) {
                    put(CalendarContract.Events.DESCRIPTION, cleanNotes)
                }
                put(CalendarContract.Events.DTSTART, startMillis)
                put(CalendarContract.Events.DTEND, endMillis)
                put(CalendarContract.Events.EVENT_TIMEZONE, TimeZone.getDefault().id)
            }
            val uri: Uri? = ctx.contentResolver.insert(CalendarContract.Events.CONTENT_URI, values)
            val insertedId = uri?.lastPathSegment
            val insertedIdLong = insertedId?.toLongOrNull()
            if (insertedId.isNullOrEmpty() || insertedIdLong == null) {
                return ProviderBridgeResult.Failure(
                    ERROR_PROVIDER_FAILED,
                    "CalendarContract.Events.insert returned no event ID"
                )
            }

            for (attendee in cleanAttendees) {
                try {
                    val attendeeValues = ContentValues().apply {
                        put(CalendarContract.Attendees.EVENT_ID, insertedIdLong)
                        put(CalendarContract.Attendees.ATTENDEE_EMAIL, attendee)
                        put(CalendarContract.Attendees.ATTENDEE_NAME, attendee)
                        put(
                            CalendarContract.Attendees.ATTENDEE_RELATIONSHIP,
                            CalendarContract.Attendees.RELATIONSHIP_ATTENDEE
                        )
                        put(
                            CalendarContract.Attendees.ATTENDEE_TYPE,
                            CalendarContract.Attendees.TYPE_REQUIRED
                        )
                        put(
                            CalendarContract.Attendees.ATTENDEE_STATUS,
                            CalendarContract.Attendees.ATTENDEE_STATUS_NONE
                        )
                    }
                    ctx.contentResolver.insert(CalendarContract.Attendees.CONTENT_URI, attendeeValues)
                } catch (err: Exception) {
                    Log.w(LOG_TAG, "Failed inserting attendee '$attendee' for event $insertedId: ${err.message}")
                }
            }

            if (reminderMinutes != null && reminderMinutes >= 0) {
                try {
                    val reminderValues = ContentValues().apply {
                        put(CalendarContract.Reminders.EVENT_ID, insertedIdLong)
                        put(CalendarContract.Reminders.MINUTES, reminderMinutes)
                        put(
                            CalendarContract.Reminders.METHOD,
                            CalendarContract.Reminders.METHOD_ALERT
                        )
                    }
                    ctx.contentResolver.insert(CalendarContract.Reminders.CONTENT_URI, reminderValues)
                } catch (err: Exception) {
                    Log.w(LOG_TAG, "Failed inserting reminder ($reminderMinutes min) for event $insertedId: ${err.message}")
                }
            }

            val normalizedStartIso = Instant.ofEpochMilli(startMillis).toString()
            val normalizedEndIso = Instant.ofEpochMilli(endMillis).toString()
            val payload = mutableMapOf<String, Any>(
                "id" to insertedId,
                "event_id" to insertedId,
                "calendar_id" to targetCalendarId,
                "title" to trimmedTitle,
                "location" to cleanLocation,
                "notes" to cleanNotes,
                "start_iso" to normalizedStartIso,
                "start_time_iso" to normalizedStartIso,
                "end_iso" to normalizedEndIso,
                "end_time_iso" to normalizedEndIso,
                "attendees" to cleanAttendees
            )
            if (reminderMinutes != null && reminderMinutes >= 0) {
                payload["reminder_minutes"] = reminderMinutes
            }
            ProviderBridgeResult.Success(payload)
        } catch (err: SecurityException) {
            ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "Calendar provider rejected insert due to missing permission: ${err.message}"
            )
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Calendar event creation failed: ${err.message}", err)
            ProviderBridgeResult.Failure(
                ERROR_PROVIDER_FAILED,
                "Failed to create Android calendar event: ${err.message}"
            )
        }
    }

    private fun resolveWritablePrimaryCalendarId(ctx: Context): Long? {
        val projection = arrayOf(
            CalendarContract.Calendars._ID,
            CalendarContract.Calendars.IS_PRIMARY,
            CalendarContract.Calendars.CALENDAR_ACCESS_LEVEL,
            CalendarContract.Calendars.VISIBLE
        )
        val visibleSelection =
            "${CalendarContract.Calendars.CALENDAR_ACCESS_LEVEL} >= ? AND ${CalendarContract.Calendars.VISIBLE} = 1"
        val args = arrayOf(CalendarContract.Calendars.CAL_ACCESS_CONTRIBUTOR.toString())
        val sortOrder =
            "${CalendarContract.Calendars.IS_PRIMARY} DESC, ${CalendarContract.Calendars.CALENDAR_ACCESS_LEVEL} DESC, ${CalendarContract.Calendars._ID} ASC"
        return try {
            ctx.contentResolver.query(
                CalendarContract.Calendars.CONTENT_URI,
                projection,
                visibleSelection,
                args,
                sortOrder
            )?.use { cursor ->
                val idIdx = cursor.getColumnIndex(CalendarContract.Calendars._ID)
                if (cursor.moveToFirst() && idIdx >= 0 && !cursor.isNull(idIdx)) {
                    cursor.getLong(idIdx)
                } else {
                    null
                }
            }
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Writable calendar resolution failed: ${err.message}", err)
            null
        }
    }

    fun searchContacts(
        ctx: Context,
        query: String,
        organizationFilter: String? = null,
        limit: Int? = null,
        offset: Int? = null
    ): ProviderBridgeResult<List<Map<String, Any>>> {
        if (ctx.checkSelfPermission(Manifest.permission.READ_CONTACTS) != PackageManager.PERMISSION_GRANTED) {
            return ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "READ_CONTACTS permission is required to search Android contacts"
            )
        }
        val boundedLimit = (limit ?: DEFAULT_QUERY_LIMIT).coerceIn(1, MAX_QUERY_LIMIT)
        val boundedOffset = (offset ?: 0).coerceAtLeast(0)
        val trimmedQuery = query.trim()
        val trimmedOrg = organizationFilter?.trim().orEmpty()

        return try {
            val contactsById = LinkedHashMap<String, AggregatedContact>()
            if (trimmedQuery.isEmpty() && trimmedOrg.isEmpty()) {
                queryPaginatedContactHeaders(ctx, boundedLimit, boundedOffset, contactsById)
            } else {
                val matchedIds = findMatchingContactIds(ctx, trimmedQuery, trimmedOrg)
                if (matchedIds.isNotEmpty()) {
                    loadContactHeadersByIds(ctx, matchedIds, contactsById)
                }
            }

            if (contactsById.isEmpty()) {
                return ProviderBridgeResult.Success(emptyList())
            }

            enrichContactsFromDataTable(ctx, contactsById)

            val needleLower = trimmedQuery.lowercase()
            val orgLower = trimmedOrg.lowercase()
            val filtered = contactsById.values.filter { entry ->
                val matchesQuery = needleLower.isEmpty() ||
                    entry.displayName.lowercase().contains(needleLower) ||
                    entry.phoneNumbers.any { it.lowercase().contains(needleLower) } ||
                    entry.emails.any { it.lowercase().contains(needleLower) } ||
                    (entry.organization?.lowercase()?.contains(needleLower) == true) ||
                    entry.notes.any { it.lowercase().contains(needleLower) }
                val matchesOrg = orgLower.isEmpty() ||
                    (entry.organization?.lowercase()?.contains(orgLower) == true)
                matchesQuery && matchesOrg
            }.sortedBy { it.displayName.lowercase() }

            val paged = if (trimmedQuery.isEmpty() && trimmedOrg.isEmpty()) {
                filtered.take(boundedLimit)
            } else {
                filtered.drop(boundedOffset).take(boundedLimit)
            }

            val wireList = paged.map { entry ->
                val phones = entry.phoneNumbers.toList()
                val emails = entry.emails.toList()
                val joinedNotes = entry.notes.joinToString("\n").trim()
                val map = mutableMapOf<String, Any>(
                    "contact_id" to entry.contactId,
                    "display_name" to entry.displayName,
                    "emails" to emails,
                    "phone_numbers" to phones,
                    "phones" to phones,
                    "organization" to (entry.organization ?: "")
                )
                if (joinedNotes.isNotEmpty()) {
                    map["notes"] = joinedNotes
                    map["note"] = joinedNotes
                }
                entry.birthday?.takeIf { it.isNotBlank() }?.let { map["birthday"] = it }
                map
            }
            ProviderBridgeResult.Success(wireList)
        } catch (err: SecurityException) {
            ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "Contacts provider rejected query due to missing permission: ${err.message}"
            )
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Contacts search failed: ${err.message}", err)
            ProviderBridgeResult.Failure(
                ERROR_PROVIDER_FAILED,
                "Contacts search failed: ${err.message}"
            )
        }
    }

    private fun queryPaginatedContactHeaders(
        ctx: Context,
        limit: Int,
        offset: Int,
        out: LinkedHashMap<String, AggregatedContact>
    ) {
        val projection = arrayOf(
            ContactsContract.Contacts._ID,
            ContactsContract.Contacts.DISPLAY_NAME_PRIMARY
        )
        ctx.contentResolver.query(
            ContactsContract.Contacts.CONTENT_URI,
            projection,
            null,
            null,
            "${ContactsContract.Contacts.DISPLAY_NAME_PRIMARY} COLLATE NOCASE ASC"
        )?.use { cursor ->
            val idIdx = cursor.getColumnIndex(ContactsContract.Contacts._ID)
            val nameIdx = cursor.getColumnIndex(ContactsContract.Contacts.DISPLAY_NAME_PRIMARY)
            var skipped = 0
            while (cursor.moveToNext() && out.size < limit) {
                if (skipped < offset) {
                    skipped += 1
                    continue
                }
                val id = if (idIdx >= 0) cursor.getString(idIdx)?.trim().orEmpty() else ""
                if (id.isEmpty()) continue
                val name = if (nameIdx >= 0) cursor.getString(nameIdx)?.trim().orEmpty() else ""
                out[id] = AggregatedContact(
                    contactId = id,
                    displayName = name.ifEmpty { "Unknown" }
                )
            }
        }
    }

    private fun findMatchingContactIds(
        ctx: Context,
        query: String,
        organizationFilter: String
    ): Set<String> {
        val matchedIds = linkedSetOf<String>()
        val targetMimeTypes = arrayOf(
            ContactsContract.CommonDataKinds.Phone.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Email.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Organization.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Note.CONTENT_ITEM_TYPE
        )
        if (query.isNotEmpty()) {
            val escaped = "%${escapeLikePattern(query)}%"
            ctx.contentResolver.query(
                ContactsContract.Contacts.CONTENT_URI,
                arrayOf(ContactsContract.Contacts._ID),
                "${ContactsContract.Contacts.DISPLAY_NAME_PRIMARY} LIKE ? ESCAPE '\\'",
                arrayOf(escaped),
                null
            )?.use { cursor ->
                val idIdx = cursor.getColumnIndex(ContactsContract.Contacts._ID)
                while (cursor.moveToNext()) {
                    val id = if (idIdx >= 0) cursor.getString(idIdx)?.trim().orEmpty() else ""
                    if (id.isNotEmpty()) matchedIds.add(id)
                }
            }

            val mimePlaceholders = targetMimeTypes.joinToString(",") { "?" }
            val dataArgs = arrayOf(escaped, *targetMimeTypes)
            ctx.contentResolver.query(
                ContactsContract.Data.CONTENT_URI,
                arrayOf(ContactsContract.Data.CONTACT_ID),
                "${ContactsContract.Data.DATA1} LIKE ? ESCAPE '\\' AND ${ContactsContract.Data.MIMETYPE} IN ($mimePlaceholders)",
                dataArgs,
                null
            )?.use { cursor ->
                val idIdx = cursor.getColumnIndex(ContactsContract.Data.CONTACT_ID)
                while (cursor.moveToNext()) {
                    val id = if (idIdx >= 0) cursor.getString(idIdx)?.trim().orEmpty() else ""
                    if (id.isNotEmpty()) matchedIds.add(id)
                }
            }
        } else if (organizationFilter.isNotEmpty()) {
            val escapedOrg = "%${escapeLikePattern(organizationFilter)}%"
            ctx.contentResolver.query(
                ContactsContract.Data.CONTENT_URI,
                arrayOf(ContactsContract.Data.CONTACT_ID),
                "${ContactsContract.CommonDataKinds.Organization.COMPANY} LIKE ? ESCAPE '\\' AND ${ContactsContract.Data.MIMETYPE} = ?",
                arrayOf(escapedOrg, ContactsContract.CommonDataKinds.Organization.CONTENT_ITEM_TYPE),
                null
            )?.use { cursor ->
                val idIdx = cursor.getColumnIndex(ContactsContract.Data.CONTACT_ID)
                while (cursor.moveToNext()) {
                    val id = if (idIdx >= 0) cursor.getString(idIdx)?.trim().orEmpty() else ""
                    if (id.isNotEmpty()) matchedIds.add(id)
                }
            }
        }
        return matchedIds
    }

    private fun loadContactHeadersByIds(
        ctx: Context,
        contactIds: Set<String>,
        out: LinkedHashMap<String, AggregatedContact>
    ) {
        val projection = arrayOf(
            ContactsContract.Contacts._ID,
            ContactsContract.Contacts.DISPLAY_NAME_PRIMARY
        )
        for (chunk in contactIds.chunked(SQL_IN_CHUNK_SIZE)) {
            val placeholders = chunk.joinToString(",") { "?" }
            ctx.contentResolver.query(
                ContactsContract.Contacts.CONTENT_URI,
                projection,
                "${ContactsContract.Contacts._ID} IN ($placeholders)",
                chunk.toTypedArray(),
                "${ContactsContract.Contacts.DISPLAY_NAME_PRIMARY} COLLATE NOCASE ASC"
            )?.use { cursor ->
                val idIdx = cursor.getColumnIndex(ContactsContract.Contacts._ID)
                val nameIdx = cursor.getColumnIndex(ContactsContract.Contacts.DISPLAY_NAME_PRIMARY)
                while (cursor.moveToNext()) {
                    val id = if (idIdx >= 0) cursor.getString(idIdx)?.trim().orEmpty() else ""
                    if (id.isEmpty()) continue
                    val name = if (nameIdx >= 0) cursor.getString(nameIdx)?.trim().orEmpty() else ""
                    out[id] = AggregatedContact(
                        contactId = id,
                        displayName = name.ifEmpty { "Unknown" }
                    )
                }
            }
        }
    }

    private fun enrichContactsFromDataTable(
        ctx: Context,
        contactsById: LinkedHashMap<String, AggregatedContact>
    ) {
        val projection = arrayOf(
            ContactsContract.Data.CONTACT_ID,
            ContactsContract.Data.MIMETYPE,
            ContactsContract.Data.DATA1,
            ContactsContract.Data.DATA2
        )
        val mimeTypes = arrayOf(
            ContactsContract.CommonDataKinds.Phone.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Email.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Organization.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Note.CONTENT_ITEM_TYPE,
            ContactsContract.CommonDataKinds.Event.CONTENT_ITEM_TYPE
        )
        val mimePlaceholders = mimeTypes.joinToString(",") { "?" }

        for (chunk in contactsById.keys.chunked(SQL_IN_CHUNK_SIZE)) {
            val idPlaceholders = chunk.joinToString(",") { "?" }
            val selection =
                "${ContactsContract.Data.CONTACT_ID} IN ($idPlaceholders) AND ${ContactsContract.Data.MIMETYPE} IN ($mimePlaceholders)"
            val args = (chunk + mimeTypes).toTypedArray()
            ctx.contentResolver.query(
                ContactsContract.Data.CONTENT_URI,
                projection,
                selection,
                args,
                null
            )?.use { cursor: Cursor ->
                val idIdx = cursor.getColumnIndex(ContactsContract.Data.CONTACT_ID)
                val mimeIdx = cursor.getColumnIndex(ContactsContract.Data.MIMETYPE)
                val data1Idx = cursor.getColumnIndex(ContactsContract.Data.DATA1)
                val data2Idx = cursor.getColumnIndex(ContactsContract.Data.DATA2)

                while (cursor.moveToNext()) {
                    val contactId = if (idIdx >= 0) cursor.getString(idIdx)?.trim().orEmpty() else ""
                    val entry = contactsById[contactId] ?: continue
                    val mime = if (mimeIdx >= 0) cursor.getString(mimeIdx) else continue
                    val data1 = if (data1Idx >= 0) cursor.getString(data1Idx)?.trim().orEmpty() else ""
                    if (data1.isEmpty()) continue
                    when (mime) {
                        ContactsContract.CommonDataKinds.Phone.CONTENT_ITEM_TYPE -> {
                            entry.phoneNumbers.add(data1)
                        }
                        ContactsContract.CommonDataKinds.Email.CONTENT_ITEM_TYPE -> {
                            entry.emails.add(data1)
                        }
                        ContactsContract.CommonDataKinds.Organization.CONTENT_ITEM_TYPE -> {
                            if (entry.organization.isNullOrBlank()) {
                                entry.organization = data1
                            }
                        }
                        ContactsContract.CommonDataKinds.Note.CONTENT_ITEM_TYPE -> {
                            entry.notes.add(data1)
                        }
                        ContactsContract.CommonDataKinds.Event.CONTENT_ITEM_TYPE -> {
                            val eventType = if (data2Idx >= 0 && !cursor.isNull(data2Idx)) {
                                cursor.getInt(data2Idx)
                            } else {
                                -1
                            }
                            if (eventType == ContactsContract.CommonDataKinds.Event.TYPE_BIRTHDAY &&
                                entry.birthday.isNullOrBlank()
                            ) {
                                entry.birthday = data1
                            }
                        }
                    }
                }
            }
        }
    }

    fun createContact(
        ctx: Context,
        displayName: String?,
        phone: String?,
        email: String?,
        organization: String?,
        note: String?
    ): ProviderBridgeResult<Map<String, Any>> {
        if (ctx.checkSelfPermission(Manifest.permission.WRITE_CONTACTS) != PackageManager.PERMISSION_GRANTED) {
            return ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "WRITE_CONTACTS permission is required to create Android contacts"
            )
        }
        val cleanName = displayName?.trim().orEmpty()
        if (cleanName.isEmpty()) {
            return ProviderBridgeResult.Failure(ERROR_INVALID_ARGS, "display_name is required for contacts_create")
        }
        val cleanPhone = phone?.trim().orEmpty()
        val cleanEmail = email?.trim().orEmpty()
        val cleanOrg = organization?.trim().orEmpty()
        val cleanNote = note?.trim().orEmpty()

        val ops = ArrayList<ContentProviderOperation>()
        ops.add(
            ContentProviderOperation.newInsert(ContactsContract.RawContacts.CONTENT_URI)
                .withValue(ContactsContract.RawContacts.ACCOUNT_TYPE, null)
                .withValue(ContactsContract.RawContacts.ACCOUNT_NAME, null)
                .build()
        )
        ops.add(
            ContentProviderOperation.newInsert(ContactsContract.Data.CONTENT_URI)
                .withValueBackReference(ContactsContract.Data.RAW_CONTACT_ID, 0)
                .withValue(
                    ContactsContract.Data.MIMETYPE,
                    ContactsContract.CommonDataKinds.StructuredName.CONTENT_ITEM_TYPE
                )
                .withValue(ContactsContract.CommonDataKinds.StructuredName.DISPLAY_NAME, cleanName)
                .build()
        )
        if (cleanPhone.isNotEmpty()) {
            ops.add(
                ContentProviderOperation.newInsert(ContactsContract.Data.CONTENT_URI)
                    .withValueBackReference(ContactsContract.Data.RAW_CONTACT_ID, 0)
                    .withValue(
                        ContactsContract.Data.MIMETYPE,
                        ContactsContract.CommonDataKinds.Phone.CONTENT_ITEM_TYPE
                    )
                    .withValue(ContactsContract.CommonDataKinds.Phone.NUMBER, cleanPhone)
                    .withValue(
                        ContactsContract.CommonDataKinds.Phone.TYPE,
                        ContactsContract.CommonDataKinds.Phone.TYPE_MOBILE
                    )
                    .build()
            )
        }
        if (cleanEmail.isNotEmpty()) {
            ops.add(
                ContentProviderOperation.newInsert(ContactsContract.Data.CONTENT_URI)
                    .withValueBackReference(ContactsContract.Data.RAW_CONTACT_ID, 0)
                    .withValue(
                        ContactsContract.Data.MIMETYPE,
                        ContactsContract.CommonDataKinds.Email.CONTENT_ITEM_TYPE
                    )
                    .withValue(ContactsContract.CommonDataKinds.Email.ADDRESS, cleanEmail)
                    .withValue(
                        ContactsContract.CommonDataKinds.Email.TYPE,
                        ContactsContract.CommonDataKinds.Email.TYPE_HOME
                    )
                    .build()
            )
        }
        if (cleanOrg.isNotEmpty()) {
            ops.add(
                ContentProviderOperation.newInsert(ContactsContract.Data.CONTENT_URI)
                    .withValueBackReference(ContactsContract.Data.RAW_CONTACT_ID, 0)
                    .withValue(
                        ContactsContract.Data.MIMETYPE,
                        ContactsContract.CommonDataKinds.Organization.CONTENT_ITEM_TYPE
                    )
                    .withValue(ContactsContract.CommonDataKinds.Organization.COMPANY, cleanOrg)
                    .withValue(
                        ContactsContract.CommonDataKinds.Organization.TYPE,
                        ContactsContract.CommonDataKinds.Organization.TYPE_WORK
                    )
                    .build()
            )
        }
        if (cleanNote.isNotEmpty()) {
            ops.add(
                ContentProviderOperation.newInsert(ContactsContract.Data.CONTENT_URI)
                    .withValueBackReference(ContactsContract.Data.RAW_CONTACT_ID, 0)
                    .withValue(
                        ContactsContract.Data.MIMETYPE,
                        ContactsContract.CommonDataKinds.Note.CONTENT_ITEM_TYPE
                    )
                    .withValue(ContactsContract.CommonDataKinds.Note.NOTE, cleanNote)
                    .build()
            )
        }

        return try {
            val batchResults = ctx.contentResolver.applyBatch(ContactsContract.AUTHORITY, ops)
            val rawContactUri = batchResults.firstOrNull()?.uri
            val resolvedContactId = resolveContactIdFromRawUri(ctx, rawContactUri)
                ?: rawContactUri?.lastPathSegment
                ?: return ProviderBridgeResult.Failure(
                    ERROR_PROVIDER_FAILED,
                    "Contacts provider batch insert returned no contact ID"
                )
            val phones = if (cleanPhone.isNotEmpty()) listOf(cleanPhone) else emptyList()
            val emails = if (cleanEmail.isNotEmpty()) listOf(cleanEmail) else emptyList()
            val payload = mutableMapOf<String, Any>(
                "contact_id" to resolvedContactId,
                "display_name" to cleanName,
                "phone_numbers" to phones,
                "phones" to phones,
                "emails" to emails,
                "organization" to cleanOrg
            )
            if (cleanNote.isNotEmpty()) {
                payload["note"] = cleanNote
                payload["notes"] = cleanNote
            }
            ProviderBridgeResult.Success(payload)
        } catch (err: SecurityException) {
            ProviderBridgeResult.Failure(
                ERROR_PERMISSION_DENIED,
                "Contacts provider rejected insert due to missing permission: ${err.message}"
            )
        } catch (err: Exception) {
            Log.w(LOG_TAG, "contacts_create batch insert failed: ${err.message}", err)
            ProviderBridgeResult.Failure(
                ERROR_PROVIDER_FAILED,
                "Failed to create Android contact: ${err.message}"
            )
        }
    }

    private fun resolveContactIdFromRawUri(ctx: Context, rawContactUri: Uri?): String? {
        if (rawContactUri == null) return null
        return try {
            ctx.contentResolver.query(
                rawContactUri,
                arrayOf(ContactsContract.RawContacts.CONTACT_ID),
                null,
                null,
                null
            )?.use { cursor ->
                val idx = cursor.getColumnIndex(ContactsContract.RawContacts.CONTACT_ID)
                if (cursor.moveToFirst() && idx >= 0 && !cursor.isNull(idx)) {
                    cursor.getLong(idx).toString()
                } else {
                    null
                }
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Fallback to rawContactId after lookup error: ${err.message}")
            null
        }
    }
}
