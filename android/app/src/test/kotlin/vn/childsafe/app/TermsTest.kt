package vn.childsafe.app

import android.app.AlertDialog
import android.content.Context
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.CheckBox
import android.os.Looper
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.LooperMode
import org.robolectric.shadows.ShadowDialog

/** The app asks for consent to the terms before use, and the camera never starts without it. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28,35])
@LooperMode(LooperMode.Mode.PAUSED)
class TermsTest {
    private val context: Context get() = RuntimeEnvironment.getApplication()
    @Before fun before() { Terms.withdraw(context); CameraData.running=false }

    private fun latest() = ShadowDialog.getLatestDialog() as AlertDialog?
    private fun checkbox(view: View): CheckBox? = when (view) {
        is CheckBox -> view
        is ViewGroup -> (0 until view.childCount).firstNotNullOfOrNull { checkbox(view.getChildAt(it)) }
        else -> null
    }
    private fun agreeBox(dialog: AlertDialog) = checkbox(dialog.window!!.decorView)!!

    @Test fun firstLaunchAsksAndAgreeNeedsTheTick() {
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        shadowOf(Looper.getMainLooper()).idle()
        val dialog = latest()!!
        assertTrue(dialog.isShowing)
        val ok: Button = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
        assertFalse(ok.isEnabled)
        agreeBox(dialog).isChecked = true
        assertTrue(ok.isEnabled)
        ok.performClick(); shadowOf(Looper.getMainLooper()).idle()
        assertTrue(Terms.accepted(context))
        assertFalse(dialog.isShowing)
        assertFalse(activity.isFinishing)
    }

    @Test fun decliningClosesTheApp() {
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        shadowOf(Looper.getMainLooper()).idle()
        latest()!!.getButton(AlertDialog.BUTTON_NEGATIVE).performClick(); shadowOf(Looper.getMainLooper()).idle()
        assertFalse(Terms.accepted(context))
        assertTrue(activity.isFinishing)
    }

    @Test fun acceptedTermsAreNotAskedAgainUntilTheVersionChangesOrConsentIsWithdrawn() {
        Terms.accept(context)
        Robolectric.buildActivity(MainActivity::class.java).setup()
        shadowOf(Looper.getMainLooper()).idle()
        assertTrue(latest()?.isShowing != true)
        context.getSharedPreferences("childsafe_terms", Context.MODE_PRIVATE).edit().putString("accepted_version", "old").commit()
        assertFalse(Terms.accepted(context))
    }

    @Test fun cameraButtonAsksForConsentInsteadOfStarting() {
        val activity = Robolectric.buildActivity(CameraActivity::class.java).setup().get()
        val start = findButton(activity.window.decorView, "Bật máy camera")!!
        start.performClick(); shadowOf(Looper.getMainLooper()).idle()
        val dialog = latest()!!
        assertTrue(dialog.isShowing)
        dialog.getButton(AlertDialog.BUTTON_NEGATIVE).performClick(); shadowOf(Looper.getMainLooper()).idle()
        assertFalse(CameraData.running)
        assertFalse(Terms.accepted(context))
    }

    private fun findButton(view: View, label: String): Button? = when (view) {
        is Button -> if (view.text == label) view else null
        is ViewGroup -> (0 until view.childCount).firstNotNullOfOrNull { findButton(view.getChildAt(it), label) }
        else -> null
    }
}
