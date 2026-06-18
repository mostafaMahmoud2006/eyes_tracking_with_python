import cv2
import numpy as np
import os
import sys
import mediapipe as mp
import time
import math
from scipy.spatial.transform import Rotation as Rscipy
from collections import deque
import threading

# Path hack for MediaPipe solutions on Python 3.12
base_path = os.path.dirname(mp.__file__)
solutions_path = os.path.join(base_path, 'python', 'solutions')
if solutions_path not in sys.path:
    sys.path.append(solutions_path)


class CheatingDetector:
    def __init__(self, student_id="Student_01"):
        self.id = student_id
        self.history = deque(maxlen=30)
        self.strict_mode = False
        self.cheating_cooldown = 0  # منع التقلب السريع بين الحالات

    def update(self, is_looking_away):
        """
        تحديث حالة الكشف عن الغش
        تستخدم hysteresis (تأخر) لمنع التقلب السريع
        """
        self.history.append(is_looking_away)
        suspicious_count = sum(self.history)

        threshold_suspicious = 5 if self.strict_mode else 10
        threshold_cheating = 15 if self.strict_mode else 25

        if suspicious_count > threshold_cheating:
            return "CHEATING"
        elif suspicious_count > threshold_suspicious:
            return "SUSPICIOUS"
        return "NORMAL"


class EyeTracker:
    def __init__(self):
        self.filter_length = 10
        self.gaze_length = 350
        self.combined_gaze_directions = deque(maxlen=self.filter_length)
        self.R_ref_nose = [None]

        import mediapipe as mp

        mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.nose_indices = [4, 45, 275, 220, 440, 1, 5, 51, 281, 44, 274, 241,
                             461, 125, 354, 218, 438, 195, 167, 393, 165, 391,
                             3, 248]

        self.left_sphere_locked = False
        self.left_sphere_local_offset = None
        self.left_calibration_nose_scale = None

        self.right_sphere_locked = False
        self.right_sphere_local_offset = None
        self.right_calibration_nose_scale = None

        self.base_radius = 20
        self.detector = CheatingDetector("Student_01")

        self.MONITOR_WIDTH = 1920
        self.MONITOR_HEIGHT = 1080
        self.calibration_offset_yaw = 0
        self.calibration_offset_pitch = 0

        # ===== القيم المرجعية (BASELINE) =====
        self.baseline_yaw = None
        self.baseline_pitch = None
        self.baseline_head_yaw = 0
        self.baseline_head_pitch = 0
        self.calibration_frames = 0
        self.calibration_complete = False

        # History buffer for frame decisions (0=NORMAL, 1=SUSPICIOUS, 2=CHEATING)
        self.state_history = deque(maxlen=30)
        self.yaw_history = deque(maxlen=5)
        self.pitch_history = deque(maxlen=5)

        # ===== النطاقات الأفقية (YAW - يمين/يسار) - معايير عادلة =====
        # الشخص الطبيعي قد ينظر قليلاً جانباً دون تقصد
        self.yaw_normal_range = 8  # ±8° من baseline = عادي تماماً ✅
        self.yaw_warning_range = 16  # ±16° من baseline = تحذير ⚠️
        self.yaw_cheating_range = 25  # ±25° من baseline = غش واضح ❌

        # ===== النطاقات العمودية (PITCH - أعلى/أسفل) - معايير عادلة =====
        # الشخص قد ينظر قليلاً أعلى أو أسفل بشكل طبيعي
        self.pitch_up_normal = 6  # نظر لأعلى حتى +6° = عادي ✅
        self.pitch_up_warning = 12  # نظر لأعلى حتى +12° = تحذير ⚠️
        self.pitch_up_cheating = 20  # نظر لأعلى أكثر من +20° = غش ❌

        self.pitch_down_normal = -10  # نظر لأسفل حتى -10° = عادي ✅
        self.pitch_down_warning = -16  # نظر لأسفل حتى -16° = تحذير ⚠️
        self.pitch_down_cheating = -28  # نظر لأسفل أقل من -28° = غش ❌

        self.strict_mode = False
        self.debug_mode = True
        self.frame_count = 0

        # ===== إحصائيات الجلسة =====
        self.stats = {
            'normal_frames': 0,
            'warning_frames': 0,
            'cheating_frames': 0,
            'total_frames': 0
        }

    def _rot_x(self, a):
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], dtype=float)

    def _rot_y(self, a):
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], dtype=float)

    def _normalize(self, v):
        v = np.asarray(v, dtype=float)
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    def compute_scale(self, points_3d):
        n = len(points_3d)
        total = 0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(points_3d[i] - points_3d[j])
                total += dist
                count += 1
        return total / count if count > 0 else 1.0

    def draw_wireframe_cube(self, frame, center, R, w, h, size=80):
        right = R[:, 0]
        up = -R[:, 1]
        forward = -R[:, 2]
        hw, hh, hd = size, size, size

        def corner(x_sign, y_sign, z_sign):
            return (center + x_sign * hw * right + y_sign * hh * up + z_sign * hd * forward)

        corners = [corner(x, y, z) for x in [-1, 1] for y in [1, -1] for z in [-1, 1]]
        projected = [(int(pt[0]), int(pt[1])) for pt in corners]
        edges = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for i, j in edges:
            cv2.line(frame, projected[i], projected[j], (255, 128, 0), 2)

    def compute_coordinate_box(self, frame, face_landmarks, indices, ref_matrix_container, w, h, size=80):
        points_3d = np.array(
            [[face_landmarks[i].x * w, face_landmarks[i].y * h, face_landmarks[i].z * w] for i in indices])
        center = np.mean(points_3d, axis=0)
        centered = points_3d - center
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvecs = eigvecs[:, np.argsort(-eigvals)]
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 2] *= -1
        r = Rscipy.from_matrix(eigvecs)
        roll, pitch, yaw = r.as_euler('zyx', degrees=False)
        R_final = Rscipy.from_euler('zyx', [roll, pitch, yaw]).as_matrix()

        if ref_matrix_container[0] is None:
            ref_matrix_container[0] = R_final.copy()
        else:
            R_ref = ref_matrix_container[0]
            for i in range(3):
                if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                    R_final[:, i] *= -1
        return center, R_final, points_3d

    def convert_gaze_to_screen(self, combined_gaze_direction):
        reference_forward = np.array([0, 0, -1])
        avg_direction = combined_gaze_direction / np.linalg.norm(combined_gaze_direction)
        xz_proj = np.array([avg_direction[0], 0, avg_direction[2]])
        xz_proj /= np.linalg.norm(xz_proj)
        yaw_rad = math.acos(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0))
        if avg_direction[0] < 0: yaw_rad = -yaw_rad
        yz_proj = np.array([0, avg_direction[1], avg_direction[2]])
        yz_proj /= np.linalg.norm(yz_proj)
        pitch_rad = math.acos(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0))
        if avg_direction[1] > 0: pitch_rad = -pitch_rad

        yaw_deg = np.degrees(yaw_rad)
        pitch_deg = np.degrees(pitch_rad)
        raw_yaw, raw_pitch = yaw_deg, pitch_deg

        yawDegrees = 15
        pitchDegrees = 5.0

        yaw_deg += self.calibration_offset_yaw
        pitch_deg += self.calibration_offset_pitch

        screen_x = int(((yaw_deg + yawDegrees) / (2 * yawDegrees)) * self.MONITOR_WIDTH)
        screen_y = int(((pitchDegrees - pitch_deg) / (2 * pitchDegrees)) * self.MONITOR_HEIGHT)
        screen_x = max(10, min(screen_x, self.MONITOR_WIDTH - 10))
        screen_y = max(10, min(screen_y, self.MONITOR_HEIGHT - 10))

        return screen_x, screen_y, raw_yaw, raw_pitch

    def calibrate_baseline(self, yaw, pitch):
        """
        معايرة القيم المرجعية
        تستخدم 50 إطار للحصول على معايرة دقيقة جداً
        """
        if not self.calibration_complete:
            if self.baseline_yaw is None:
                self.baseline_yaw = yaw
                self.baseline_pitch = pitch
                self.calibration_frames = 1
            else:
                # حساب المتوسط المتدرج بدقة
                self.baseline_yaw = (self.baseline_yaw * self.calibration_frames + yaw) / (self.calibration_frames + 1)
                self.baseline_pitch = (self.baseline_pitch * self.calibration_frames + pitch) / (
                        self.calibration_frames + 1)
                self.calibration_frames += 1

            # زيادة عدد الإطارات للمعايرة من 30 إلى 50 للدقة الأفضل
            if self.calibration_frames >= 50:
                self.calibration_complete = True
                print(f"\n✅ اكتملت المعايرة بنجاح!")
                print(f"📍 نقطة المرجع (Baseline):")
                print(f"   • Yaw (يمين/يسار): {self.baseline_yaw:.2f}°")
                print(f"   • Pitch (أعلى/أسفل): {self.baseline_pitch:.2f}°")
                print(f"\n📊 النطاقات المسموح بها:")
                print(f"\n   ✅ طبيعي (NORMAL):")
                print(f"      • يمين/يسار: ±{self.yaw_normal_range}°")
                print(f"      • أعلى: +{self.pitch_up_normal}°")
                print(f"      • أسفل: {self.pitch_down_normal}°")
                print(f"\n   ⚠️  تحذير (WARNING):")
                print(f"      • يمين/يسار: ±{self.yaw_warning_range}°")
                print(f"      • أعلى: +{self.pitch_up_warning}°")
                print(f"      • أسفل: {self.pitch_down_warning}°")
                print(f"\n   ❌ غش واضح (CHEATING):")
                print(f"      • يمين/يسار: ±{self.yaw_cheating_range}°+")
                print(f"      • أعلى: +{self.pitch_up_cheating}°+")
                print(f"      • أسفل: {self.pitch_down_cheating}°-\n")

    def get_smoothed_angles(self, yaw, pitch):
        """
        الحصول على زوايا ملساء باستخدام المتوسط المتحرك
        يقلل من الضوضاء والقراءات المشوشة
        """
        self.yaw_history.append(yaw)
        self.pitch_history.append(pitch)

        smoothed_yaw = np.mean(self.yaw_history) if self.yaw_history else yaw
        smoothed_pitch = np.mean(self.pitch_history) if self.pitch_history else pitch

        return smoothed_yaw, smoothed_pitch

    def set_strict_mode(self, enabled: bool):
        """
        تفعيل الوضع الصارم (للاختبارات الحساسة)
        """
        self.strict_mode = enabled
        self.detector.strict_mode = enabled
        if enabled:
            # وضع صارم: نطاقات أصغر (للاختبارات الصارمة)
            self.yaw_normal_range = 6
            self.yaw_warning_range = 12
            self.yaw_cheating_range = 20

            self.pitch_up_normal = 4
            self.pitch_up_warning = 10
            self.pitch_up_cheating = 16

            self.pitch_down_normal = -8
            self.pitch_down_warning = -14
            self.pitch_down_cheating = -24
            print("🔴 الوضع الصارم مفعل (Strict Mode)")
        else:
            # وضع عادي: نطاقات معقولة
            self.yaw_normal_range = 8
            self.yaw_warning_range = 16
            self.yaw_cheating_range = 25

            self.pitch_up_normal = 6
            self.pitch_up_warning = 12
            self.pitch_up_cheating = 20

            self.pitch_down_normal = -10
            self.pitch_down_warning = -16
            self.pitch_down_cheating = -28
            print("🟢 الوضع العادي (Normal Mode)")

    def evaluate_gaze(self, eye_yaw, eye_pitch, head_yaw, head_pitch):
        """
        ✅ تقييم النظر باستخدام النطاقات العادلة (Head + Eyes)
        """

        if not self.calibration_complete:
            return "NORMAL", "🟡 جاري المعايرة... انظر للشاشة مباشرة"

        # الحصول على زوايا ملساء
        smoothed_yaw, smoothed_pitch = self.get_smoothed_angles(eye_yaw, eye_pitch)

        # حساب الفرق من الـ baseline للعيون
        eye_yaw_diff = smoothed_yaw - self.baseline_yaw
        eye_pitch_diff = smoothed_pitch - self.baseline_pitch
        abs_eye_yaw = abs(eye_yaw_diff)

        # حساب الفرق من الـ baseline للرأس
        head_yaw_diff = head_yaw - self.baseline_head_yaw
        head_pitch_diff = head_pitch - self.baseline_head_pitch
        abs_head_yaw = abs(head_yaw_diff)

        # Tolerance Rules
        # Both head and eyes must be deviating significantly to flag cheating
        # Otherwise, natural movement (like head resting or eyes glancing) is ignored.

        is_head_warning = abs_head_yaw > 10 or abs(head_pitch_diff) > 10
        is_head_cheating = abs_head_yaw > 18 or abs(head_pitch_diff) > 18

        is_eye_warning = abs_eye_yaw > self.yaw_warning_range or eye_pitch_diff > self.pitch_up_warning or eye_pitch_diff < self.pitch_down_warning
        is_eye_cheating = abs_eye_yaw > self.yaw_cheating_range or eye_pitch_diff > self.pitch_up_cheating or eye_pitch_diff < self.pitch_down_cheating

        current_frame_state = 0 # 0=NORMAL, 1=WARNING, 2=CHEATING
        reason = f"✅ نظر طبيعي"

        # Check conditions
        if is_head_cheating and is_eye_cheating:
            current_frame_state = 2
            reason = f"❌ نظر بعيد جداً (Head: {abs_head_yaw:.1f}°, Eyes: {abs_eye_yaw:.1f}°)"
        elif is_head_warning and is_eye_warning:
            current_frame_state = 1
            reason = f"⚠️ نظر جانبي (Head: {abs_head_yaw:.1f}°, Eyes: {abs_eye_yaw:.1f}°)"

        # Append to history
        self.state_history.append(current_frame_state)

        # Tally the history (e.g., over 30 frames, which is ~1-2 seconds)
        cheating_count = sum(1 for s in self.state_history if s == 2)
        warning_count = sum(1 for s in self.state_history if s >= 1)

        threshold_suspicious = 5 if self.strict_mode else 10
        threshold_cheating = 12 if self.strict_mode else 20

        final_state = "NORMAL"
        if cheating_count > threshold_cheating:
            final_state = "CHEATING"
        elif warning_count > threshold_suspicious:
            final_state = "SUSPICIOUS"

        return final_state, reason

    def process_frame(self, frame):
        """
        معالجة الإطار الواحد
        """
        h, w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)

        state = "NORMAL"
        screen_pos = (0, 0)
        debug_text = "Initializing..."

        self.frame_count += 1
        self.stats['total_frames'] += 1

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark
            left_iris = face_landmarks[468]
            right_iris = face_landmarks[473]

            head_center, R_final, nose_points_3d = self.compute_coordinate_box(
                frame, face_landmarks, self.nose_indices, self.R_ref_nose, w, h
            )

            iris_3d_l = np.array([left_iris.x * w, left_iris.y * h, left_iris.z * w])
            iris_3d_r = np.array([right_iris.x * w, right_iris.y * h, right_iris.z * w])

            if not self.left_sphere_locked:
                self.left_sphere_local_offset = R_final.T @ (iris_3d_l - head_center)
                self.left_sphere_local_offset += self.base_radius * (R_final.T @ np.array([0, 0, 1]))
                self.left_calibration_nose_scale = self.compute_scale(nose_points_3d)
                self.left_sphere_locked = True

            if not self.right_sphere_locked:
                self.right_sphere_local_offset = R_final.T @ (iris_3d_r - head_center)
                self.right_sphere_local_offset += self.base_radius * (R_final.T @ np.array([0, 0, 1]))
                self.right_calibration_nose_scale = self.compute_scale(nose_points_3d)
                self.right_sphere_locked = True

            current_nose_scale = self.compute_scale(nose_points_3d)
            scale_l = current_nose_scale / self.left_calibration_nose_scale
            scale_r = current_nose_scale / self.right_calibration_nose_scale

            sphere_l = head_center + R_final @ (self.left_sphere_local_offset * scale_l)
            sphere_r = head_center + R_final @ (self.right_sphere_local_offset * scale_r)

            l_gaze = self._normalize(iris_3d_l - sphere_l)
            r_gaze = self._normalize(iris_3d_r - sphere_r)
            combined_dir = self._normalize((l_gaze + r_gaze) / 2)
            self.combined_gaze_directions.append(combined_dir)
            avg_dir = self._normalize(np.mean(self.combined_gaze_directions, axis=0))

            screen_x, screen_y, raw_yaw, raw_pitch = self.convert_gaze_to_screen(avg_dir)
            screen_pos = (screen_x, screen_y)

            # Extract head yaw and pitch from the stabilizer rotation matrix (R_final)
            head_forward = -R_final[:, 2]
            head_yaw = math.degrees(math.atan2(head_forward[0], -head_forward[2]))
            head_pitch = math.degrees(math.asin(max(min(head_forward[1], 1.0), -1.0)))

            # معايرة الـ baseline
            self.calibrate_baseline(raw_yaw, raw_pitch)

            # تقييم النظر
            state, debug_text = self.evaluate_gaze(raw_yaw, raw_pitch, head_yaw, head_pitch)

            # تحديث الحالة (The detector has been removed in favor of history inside evaluate_gaze, but we keep the assignment)

            # Remove stats appending because it conflicts with variable types

            # ===== الرسم على الإطار =====
            color = (0, 255, 0) if state == "NORMAL" else (0, 165, 255) if state == "SUSPICIOUS" else (0, 0, 255)
            xs = [int(lm.x * w) for lm in face_landmarks]
            ys = [int(lm.y * h) for lm in face_landmarks]

            # رسم صندوق حول الوجه
            cv2.rectangle(frame, (min(xs), min(ys)), (max(xs), max(ys)), color, 2)

            # عرض الحالة الرئيسية (كبير وواضح)
            cv2.putText(frame, state, (min(xs), min(ys) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

            # معلومات المعايرة
            if not self.calibration_complete:
                calib_text = f"Calibrating... {self.calibration_frames}/50"
                calib_color = (0, 165, 255)  # أزرق
                cv2.putText(frame, calib_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, calib_color, 2)
            else:
                cv2.putText(frame, "✓ Calibration Complete", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # القيم الحالية (عند انتهاء المعايرة)
            if self.calibration_complete:
                yaw_diff = raw_yaw - self.baseline_yaw
                pitch_diff = raw_pitch - self.baseline_pitch

                yaw_text = f"Yaw: {raw_yaw:.1f}° (Δ: {yaw_diff:+.1f}°)"
                pitch_text = f"Pitch: {raw_pitch:.1f}° (Δ: {pitch_diff:+.1f}°)"

                cv2.putText(frame, yaw_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.putText(frame, pitch_text, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # سبب الحالة (Debug Info)
            if self.debug_mode and self.calibration_complete:
                cv2.putText(frame, debug_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 255), 1)

        return frame, state, screen_pos