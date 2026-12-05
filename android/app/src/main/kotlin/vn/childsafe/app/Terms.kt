package vn.childsafe.app

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

/**
 * Terms of use for the Android app: the same terms as the web page (src/childsafe/web/static/terms.html),
 * worded for the app. Keep VERSION equal to the web page's version (tests/test_terms.py checks it); a new
 * version asks everyone again. Consent is kept only on this phone (SharedPreferences).
 */
object Terms {
    const val VERSION = "2026-12-06"
    private const val PREFS = "childsafe_terms"
    private const val KEY = "accepted_version"

    const val SUMMARY = """• ChildSafe là nguyên mẫu nghiên cứu của học sinh, KHÔNG thay thế người lớn trông trẻ; có thể bỏ sót hoặc báo nhầm.
• Hình ảnh xử lý ngay trên điện thoại; không ghi video, không gửi hình đi đâu. Máy theo dõi chỉ nhận sự kiện đã mã hóa.
• Chỉ quay người đã đồng ý; với trẻ em cần cha mẹ hoặc người giám hộ đồng ý.
• Thử nghiệm chỉ dùng đạo cụ an toàn, không dùng dao, kéo thật."""

    const val FULL = """1. ChildSafe là gì
Phần mềm thử nghiệm dùng camera để nhận biết khi vật cầm trên tay ở gần vùng miệng trên ảnh và báo cho người chăm sóc. Đây là dự án nghiên cứu của học sinh, không phải sản phẩm thương mại hay thiết bị y tế. Hệ thống chưa được kiểm thử trên trẻ em thật.

2. Giới hạn và trách nhiệm
Hệ thống có thể bỏ sót khi vật bị che, phòng tối, trẻ quay lưng hoặc ra khỏi khung hình, và có thể báo nhầm. "Chưa quan sát rõ" không có nghĩa là an toàn. Hệ thống không xác nhận việc nuốt, hóc hay nghẹn; khi khẩn cấp hãy xử lý trực tiếp và gọi 115. Người dùng chịu trách nhiệm trông trẻ và giữ vật nguy hiểm ngoài tầm với. Phần mềm được cung cấp "nguyên trạng" để học tập và nghiên cứu.

3. Camera và hình ảnh
Camera chỉ bật khi bạn bấm "Bật máy camera" và tắt khi bạn bấm tắt. Hình ảnh xử lý ngay trên điện thoại làm camera; ứng dụng không ghi video, không ghi âm và không gửi hình ra khỏi máy. Hệ thống không nhận dạng danh tính; mã số người chỉ là tạm thời.

4. Dữ liệu gửi đi
Máy camera gửi sự kiện (mức cảnh báo, khả năng quan sát, lý do, giờ) đã mã hóa AES-256-GCM qua máy chủ chuyển tiếp tới máy theo dõi đã ghép đôi. Máy chủ không có khóa giải mã và chỉ giữ lịch sử mã hóa có giới hạn thời gian. Cấu hình ghép đôi được lưu trong vùng bảo vệ của Android. Thời gian xử lý từng khung có thể ghi vào nhật ký hệ thống của máy dưới dạng số, không có ảnh.

5. Quay người khác và trẻ em
Chỉ hướng camera vào người đã đồng ý. Với trẻ em, cần sự đồng ý của cha mẹ hoặc người giám hộ hợp pháp và tuân thủ pháp luật Việt Nam về bảo vệ dữ liệu cá nhân. Nhóm tác giả không thu thập hình ảnh hay video của trẻ em. Khi thử nghiệm chỉ dùng đạo cụ mềm, đầu tù, quá lớn để nuốt; không đưa vật vào miệng.

6. Mô hình và dữ liệu của bên thứ ba
Ultralytics YOLO11 (AGPL-3.0), Google MediaPipe (Apache 2.0), ONNX Runtime (MIT), mô hình phân loại huấn luyện bằng timm/PyTorch (Apache 2.0/BSD) trên bộ ChildSUn (Kaggle ghi giấy phép "unknown": chỉ dùng cho nghiên cứu phi thương mại, có trích dẫn, không phân phối lại ảnh) và Open Images V7 (nhãn CC BY 4.0). Nhóm không phân phối lại dữ liệu huấn luyện.

7. Quyền của bạn
Không đồng ý thì không dùng được ứng dụng. Rút lại đồng ý trong Cài đặt → Điều khoản sử dụng. Ngừng gửi hoặc nhận bằng cách tắt máy camera, tắt theo dõi hoặc ngắt ghép đôi; quyền thông báo chỉnh trong cài đặt Android.

8. Thay đổi và liên hệ
Khi điều khoản thay đổi, số phiên bản đổi và ứng dụng hỏi lại. Câu hỏi về dự án xin gửi qua giáo viên hướng dẫn của nhóm."""

    fun accepted(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, null) == VERSION

    fun accept(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, VERSION).apply()
    }

    fun withdraw(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().remove(KEY).apply()
    }

    /** Consent dialog: "Đồng ý" stays disabled until the box is ticked; it cannot be dismissed by tapping outside. */
    fun ask(activity: Activity, onAccept: () -> Unit, onDecline: () -> Unit): AlertDialog {
        val pad = (16 * activity.resources.displayMetrics.density).toInt()
        val text = TextView(activity).apply {
            text = "$SUMMARY\n\nĐIỀU KHOẢN ĐẦY ĐỦ (phiên bản $VERSION)\n\n$FULL"
            textSize = 15f
            setPadding(pad, pad / 2, pad, pad / 2)
        }
        val scroll = ScrollView(activity).apply { addView(text) }
        val agree = CheckBox(activity).apply { this.text = "Tôi đã đọc và đồng ý với điều khoản sử dụng" }
        val layout = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            // A fixed share of the screen: the dialog wraps its content, so a weight would collapse to 0.
            addView(scroll, LinearLayout.LayoutParams(-1, (activity.resources.displayMetrics.heightPixels * 0.55).toInt()))
            addView(agree, LinearLayout.LayoutParams(-1, -2).apply { setMargins(pad, 0, pad, 0) })
        }
        val dialog = AlertDialog.Builder(activity)
            .setTitle("Điều khoản sử dụng ChildSafe")
            .setView(layout)
            .setCancelable(false)
            .setNegativeButton("Không đồng ý") { _, _ -> onDecline() }
            .setPositiveButton("Đồng ý") { _, _ -> accept(activity); onAccept() }
            .create()
        dialog.setCanceledOnTouchOutside(false)
        dialog.setOnShowListener {
            val ok = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
            ok.isEnabled = false
            agree.setOnCheckedChangeListener { _, checked -> ok.isEnabled = checked }
        }
        dialog.show()
        return dialog
    }

    /** Full terms with the option to withdraw consent (Settings). */
    fun showFull(activity: Activity, onWithdraw: () -> Unit): AlertDialog {
        val pad = (16 * activity.resources.displayMetrics.density).toInt()
        val text = TextView(activity).apply {
            text = "Phiên bản $VERSION. " + (if (accepted(activity)) "Máy này đã đồng ý." else "Máy này chưa đồng ý.") + "\n\n$FULL"
            textSize = 15f
            setPadding(pad, pad / 2, pad, pad / 2)
        }
        return AlertDialog.Builder(activity)
            .setTitle("Điều khoản sử dụng")
            .setView(ScrollView(activity).apply { addView(text) })
            .setNegativeButton("Rút lại đồng ý") { _, _ -> withdraw(activity); onWithdraw() }
            .setPositiveButton("Đóng", null)
            .show()
    }
}
