package vn.childsafe.core

import org.junit.Assert.*
import org.junit.Test

class MonitorStateTest {
    private fun event(seq: Long = 0, risk: Risk = Risk.DANGER, observation: Observation = Observation.DEGRADED,
                      id: String = "event-$seq", epoch: String = "one", alert: Boolean = true) =
        CameraResult(epoch, seq, id, risk, observation, "Test event", alert)

    @Test fun startsUnknownAndBootstrapDoesNotReplayAlarm() {
        val s = MonitorState()
        assertFalse(s.view(0).green)
        val v = s.accept(event(), "one", 0, 1, bootstrap = true)
        assertEquals(Risk.DANGER, v.risk)
        assertFalse(v.notify)
    }

    @Test fun separateObservationFromRiskAndFreshness() {
        val s = MonitorState()
        assertFalse(s.accept(event(risk = Risk.NORMAL), "one", 0, 0).green)
        assertTrue(s.accept(event(1, Risk.NORMAL, Observation.OBSERVABLE), "one", 0, 1).green)
        assertFalse(s.view(2501).green)
        assertEquals(Connection.STALE, s.view(2501).connection)
    }

    @Test fun staleWrongEpochAndDuplicateResultsAreIgnored() {
        val s = MonitorState()
        assertFalse(s.accept(event(), "one", 2500, 0).notify)
        assertFalse(s.accept(event(epoch = "old"), "one", 0, 1).notify)
        assertTrue(s.accept(event(), "one", 0, 2).notify)
        assertFalse(s.accept(event(), "one", 0, 3).notify)
        assertEquals(Risk.DANGER, s.view(3).risk)
    }

    @Test fun muteAndCooldownNeverLowerRisk() {
        val s = MonitorState()
        assertTrue(s.accept(event(risk = Risk.CAUTION), "one", 0, 0).notify)
        assertFalse(s.accept(event(1, Risk.CAUTION), "one", 0, 1).notify)
        assertTrue(s.accept(event(2), "one", 0, 2).notify) // escalation bypasses caution cooldown
        s.muteFor(3, 1000)
        assertFalse(s.accept(event(3), "one", 0, 3).notify)
        assertEquals(Risk.DANGER, s.view(3).risk)
    }

    @Test fun disconnectKeepsLastRiskButCannotBeGreen() {
        val s = MonitorState()
        s.accept(event(), "one", 0, 0)
        val v = s.disconnected(1)
        assertEquals(Connection.OFFLINE, v.connection)
        assertEquals(Risk.DANGER, v.risk)
        assertEquals(Observation.UNOBSERVABLE, v.observation)
        assertFalse(v.green)
    }

    @Test fun newEpochClearsStateWithoutMovingRiskToAnotherPersonOrSession() {
        val s = MonitorState()
        s.accept(event(), "one", 0, 0)
        s.beginEpoch("two")
        assertNull(s.view(1).risk)
        assertFalse(s.accept(event(epoch = "one"), "two", 0, 2).notify)
    }

    @Test fun replayedEventIdWithNewSequenceDoesNotBeep() {
        val s = MonitorState()
        assertTrue(s.accept(event(), "one", 0, 0).notify)
        assertFalse(s.accept(event(1, id = "event-0"), "one", 0, 31000).notify)
    }

    @Test fun displayedSnapshotExpiresEvenWhileNetworkRequestIsBlocked() {
        val s = MonitorState()
        val snapshot = s.accept(event(risk = Risk.NORMAL, observation = Observation.OBSERVABLE), "one", 0, 0)
        assertTrue(snapshot.atTime(2499).green)
        assertFalse(snapshot.atTime(2500).green)
        assertEquals(Connection.STALE, snapshot.atTime(8000).connection)
    }
    @Test fun manualNotificationTestsCannotOverwriteRealDanger() {
        val s=MonitorState()
        s.accept(event(),"one",0,0)
        assertTrue(s.acceptTest("test-1","one",0,1))
        assertFalse(s.acceptTest("test-1","one",0,2))
        assertEquals(Risk.DANGER,s.view(2).risk)
        assertFalse(s.acceptTest("test-2","old",0,3))
        assertFalse(s.acceptTest("test-3","one",3000,4))
        assertFalse(s.acceptTest("test-4","one",0,5,bootstrap=true))
    }
    @Test fun aDistinctNewDangerEventIsNotHiddenByThePreviousEventsCooldown() {
        val s=MonitorState()
        assertTrue(s.accept(event(),"one",0,0).notify)
        s.accept(event(1,Risk.NORMAL,Observation.OBSERVABLE,alert=false),"one",0,1000)
        assertTrue(s.accept(event(2),"one",0,2000).notify)
        assertFalse(s.accept(event(3,id="event-2"),"one",0,2100).notify)
    }

    @Test fun urgentCautionBypassesCooldownAndIsMarked() {
        val s = MonitorState()
        assertTrue(s.accept(event(risk = Risk.CAUTION), "one", 0, 0).notify)
        val urgent = s.accept(CameraResult("one", 1, "u", Risk.CAUTION, Observation.DEGRADED, "kéo dài", true, urgent = true), "one", 0, 1)
        assertTrue(urgent.notify && urgent.urgent)
        assertEquals(Risk.CAUTION, urgent.risk)
        assertFalse(s.accept(event(2, Risk.CAUTION), "one", 0, 2).urgent)
    }
}
