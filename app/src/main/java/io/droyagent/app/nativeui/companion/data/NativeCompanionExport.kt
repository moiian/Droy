package io.droyagent.app.nativeui.companion.data

import io.droyagent.app.nativeui.data.NativeApiException

// Read the same paginated visible feed as the chat screen. Anchor at the
// newest page and walk backwards; messages arriving later aren't included.
internal suspend fun companionTranscript(
    companionName: String, userName: String,
    fetch: suspend (String?) -> NativeCompanionPage,
): String {
    val pages = mutableListOf<List<NativeCompanionMessage>>()
    var before: String? = null
    var status: NativeCompanionStatus? = null
    while (true) {
        val page = fetch(before)
        if (status == null) status = page.status
        pages.add(page.messages)
        if (!page.hasMore) break
        val next = page.nextBefore ?: throw NativeApiException("malformed_response")
        val seq = next.removePrefix("seq:").toLongOrNull()
        val previous = before?.removePrefix("seq:")?.toLongOrNull()
        if (!next.startsWith("seq:") || seq == null || seq < 1 || (previous != null && seq >= previous))
            throw NativeApiException("malformed_response")
        before = next
    }
    return renderCompanionTranscript(companionName, userName, pages.asReversed().flatten().distinctBy { it.id }, status)
}

private val pastedCredential = Regex("""(?i)(\bBearer\s+|\b(?:api[_ -]?key|access[_ -]?token|password|密码|令牌)\s*[:=：]\s*)[^\s,;]+|\bsk-[A-Za-z0-9_-]{8,}""")
private fun exportText(value: String): String = pastedCredential.replace(value) { match ->
    match.groups[1]?.value.orEmpty() + "[redacted]"
}
internal fun renderCompanionTranscript(companionName: String, userName: String,
    messages: List<NativeCompanionMessage>, status: NativeCompanionStatus? = null): String = buildString {
    appendLine("Droy — " + exportText(companionName))
    if (status?.phase == "error" || status?.error != null) appendLine("[Reply incomplete at export time]")
    appendLine()
    for (message in visibleCompanionMessages(messages)) {
        if (message.role !in setOf("user", "assistant")) continue
        val sender = if (message.role == "user") userName.ifBlank { "User" } else companionName
        appendLine("[" + message.createdAt + "] " + exportText(sender) + " (" + message.role + ") [" + message.status + "]")
        if (message.text.isNotEmpty()) appendLine(exportText(message.text))
        for (attachment in message.attachments)
            appendLine("[Attachment: " + exportText(attachment.name) + "; " + attachment.mediaType + "; " + attachment.bytes + " bytes]")
        message.voice?.let { voice ->
            appendLine("[Voice" + voice.durationMs?.let { "; " + it + " ms" }.orEmpty() + voice.transcriptionState?.let { "; " + it }.orEmpty() + "]")
            val transcript = message.transcript ?: voice.transcript
            if (!transcript.isNullOrBlank() && transcript != message.text) appendLine(exportText(transcript))
        }
        message.stickerId?.let { appendLine("[Sticker: " + exportText(it) + "]") }
        appendLine()
    }
}
