import os
import cv2

try:
    import mediapipe as mp
except Exception as exc:
    mp = None
    MP_IMPORT_ERROR = exc
else:
    MP_IMPORT_ERROR = None

try:
    import pygame
except Exception:
    pygame = None

AUDIO_FILE = 'Musik.MP3'  # Letakkan file audio TikTok Anda di folder ini dengan nama ini.


class PuzzleCamera:
    def __init__(self, camera_index=0, rows=3, cols=3, blur_ksize=41):
        self.cap = cv2.VideoCapture(camera_index)
        self.rows = rows
        self.cols = cols
        self.blur_ksize = blur_ksize
        self.mp_hands = None
        self.hands = None
        self.mp_drawing = None
        self.mp_import_error = MP_IMPORT_ERROR
        self.audio_ready = False
        self.audio_playing = False

        if mp is not None:
            try:
                self.mp_hands = mp.solutions.hands
                self.hands = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.6,
                    min_tracking_confidence=0.5,
                )
                self.mp_drawing = mp.solutions.drawing_utils
            except Exception as exc:
                self.mp_import_error = exc
                self.mp_hands = None
                self.hands = None
                self.mp_drawing = None

        self.audio_error = None
        if pygame is not None and os.path.isfile(AUDIO_FILE):
            try:
                pygame.mixer.init()
                pygame.mixer.music.load(AUDIO_FILE)
                pygame.mixer.music.set_volume(0.7)
                self.audio_ready = True
            except Exception as exc:
                self.audio_ready = False
                self.audio_error = str(exc)

    def play_audio(self):
        if self.audio_ready and not self.audio_playing:
            try:
                pygame.mixer.music.play(-1)
                self.audio_playing = True
            except Exception:
                self.audio_playing = False

    def stop_audio(self):
        if self.audio_ready and self.audio_playing:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
            self.audio_playing = False

    def get_cell_from_point(self, x, y, width, height):
        cell_w = width // self.cols
        cell_h = height // self.rows
        col = min(self.cols - 1, x // cell_w)
        row = min(self.rows - 1, y // cell_h)
        return int(row), int(col)

    def apply_puzzle_effect(self, frame, active_cell):
        blurred = cv2.GaussianBlur(frame, (self.blur_ksize, self.blur_ksize), 0)
        output = blurred.copy()

        height, width = frame.shape[:2]
        cell_w = width // self.cols
        cell_h = height // self.rows

        for row in range(self.rows):
            for col in range(self.cols):
                y0 = row * cell_h
                x0 = col * cell_w
                y1 = y0 + cell_h
                x1 = x0 + cell_w

                if active_cell == (row, col):
                    output[y0:y1, x0:x1] = frame[y0:y1, x0:x1]

                cv2.rectangle(output, (x0, y0), (x1, y1), (255, 255, 255), 2)

        return output

    def get_finger_states(self, hand_landmarks):
        landmarks = hand_landmarks.landmark
        is_up = lambda tip, pip: landmarks[tip].y < landmarks[pip].y

        index_up = is_up(self.mp_hands.HandLandmark.INDEX_FINGER_TIP, self.mp_hands.HandLandmark.INDEX_FINGER_PIP)
        middle_up = is_up(self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP, self.mp_hands.HandLandmark.MIDDLE_FINGER_PIP)
        ring_up = is_up(self.mp_hands.HandLandmark.RING_FINGER_TIP, self.mp_hands.HandLandmark.RING_FINGER_PIP)
        pinky_up = is_up(self.mp_hands.HandLandmark.PINKY_TIP, self.mp_hands.HandLandmark.PINKY_PIP)
        return index_up, middle_up, ring_up, pinky_up

    def is_two_fingers(self, hand_landmarks):
        index_up, middle_up, ring_up, pinky_up = self.get_finger_states(hand_landmarks)
        return index_up and middle_up and not ring_up and not pinky_up

    def on_mouse_event(self, event, x, y, flags, param):
        pass

    def run(self):
        if not self.cap.isOpened():
            raise RuntimeError("Tidak dapat membuka kamera. Pastikan kamera terhubung.")

        self.play_audio()

        cv2.namedWindow('Puzzle Camera')

        while True:
            success, frame = self.cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            two_fingers_detected = False
            if self.hands is not None:
                results = self.hands.process(rgb_frame)
                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    two_fingers_detected = self.is_two_fingers(hand_landmarks)

                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1),
                    )

            if two_fingers_detected:
                blurred_frame = cv2.GaussianBlur(frame, (self.blur_ksize, self.blur_ksize), 0)
                result_frame = cv2.addWeighted(blurred_frame, 0.8, frame, 0.2, 0)
                cv2.putText(result_frame, 'Blur aktif: dua jari terdeteksi', (20, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(result_frame, 'Gesture lain = kembali normal', (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
            else:
                result_frame = frame.copy()
                cv2.putText(result_frame, 'Normal: gunakan dua jari untuk blur', (20, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(result_frame, 'Tekan Q untuk keluar', (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

            if self.audio_ready and not self.audio_playing:
                self.play_audio()

            if self.audio_error is not None:
                cv2.putText(result_frame, 'Audio error: ' + str(self.audio_error), (20, height - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            elif self.mp_import_error is not None:
                cv2.putText(result_frame, 'Mediapipe error: ' + str(self.mp_import_error), (20, height - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

            cv2.imshow('Puzzle Camera', result_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        camera = PuzzleCamera(camera_index=0, rows=3, cols=3, blur_ksize=41)
        camera.run()
    except Exception as exc:
        print('Terjadi kesalahan:', exc)
