package io.droyagent.app.nativeui.companion

import io.droyagent.app.nativeui.companion.data.*
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class NativeCompanionExportTest {
    @Test fun exportsAllPagesInOrderWithoutInternalPayloads() = runBlocking {
        fun row(id: String, role: String, text: String, type: String = "text", status: String = "sent") =
            NativeCompanionMessage(id, role, type, text, "2026-10-01T00:00:00Z", status)
        val recent = row("b", "assistant", "Second bubble", status = "failed").copy(
            error = "PRIVATE_INTERNAL_ERROR",
            attachments = listOf(NativeCompanionAttachment("file-id", "sample.png", "image/png", 42, "PRIVATE_URL")))
        val older = row("a", "user", "First bubble\nAPI key: sk-fictionalSecret")
        val cursors = mutableListOf<String?>()
        val text = companionTranscript("Fictional role", "User") { before ->
            cursors += before
            if (before == null) NativeCompanionPage(listOf(recent), true, "seq:2", "seq:2", NativeCompanionStatus("error"))
            else NativeCompanionPage(listOf(older, row("task", "assistant", "PRIVATE_INTERNAL_TASK", "task")), false, null, "seq:1", NativeCompanionStatus())
        }
        assertEquals(listOf(null, "seq:2"), cursors)
        assertTrue(text.indexOf("First bubble") < text.indexOf("Second bubble"))
        assertTrue(text.contains("[failed]"))
        assertTrue(text.contains("sample.png"))
        assertTrue(text.contains("Reply incomplete"))
        assertTrue(text.contains("[redacted]"))
        assertFalse(text.contains("sk-fictionalSecret"))
        assertFalse(text.contains("PRIVATE_"))
    }
}
