import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import csv
from datetime import datetime, timedelta
import numpy as np
from deepface import DeepFace
from attendance_analytics import build_daily_snapshot, export_daily_report
from hand_utils import detect_hand_status

CSV_FILE = "attendance.csv"
FACES_DIR = "faces"
REPORTS_DIR = "reports"
MODEL_NAME = "Facenet512"
FACE_MATCH_THRESHOLD = 0.32
RECOGNITION_FRAME_SKIP = 4
RECOGNITION_SCALE = 0.5
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CSV_FIELDNAMES = ["name", "login_time", "logout_time", "status"]
active_users = {}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, CSV_FILE)
FACES_PATH = os.path.join(BASE_DIR, FACES_DIR)
REPORTS_PATH = os.path.join(BASE_DIR, REPORTS_DIR)

os.makedirs(FACES_PATH, exist_ok=True)
os.makedirs(REPORTS_PATH, exist_ok=True)


def clean_name(name):
    safe_chars = []
    for char in name.strip():
        if char.isalnum() or char in (" ", "_", "-"):
            safe_chars.append(char)

    return "".join(safe_chars).strip().replace(" ", "_")


def normalize_attendance_row(row):
    normalized = {field: "" for field in CSV_FIELDNAMES}

    for key, value in row.items():
        if key is None:
            continue

        normalized_key = key.strip().lower().replace(" ", "_")
        if normalized_key in normalized:
            normalized[normalized_key] = value.strip() if value is not None else ""

    return normalized


def read_attendance_rows():
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        return [normalize_attendance_row(row) for row in reader]


def write_attendance_rows(rows):
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def ensure_attendance_csv():
    if not os.path.exists(CSV_PATH):
        write_attendance_rows([])
        return

    write_attendance_rows(read_attendance_rows())


def get_face_images():
    return [
        img
        for img in os.listdir(FACES_PATH)
        if img.lower().endswith(IMAGE_EXTENSIONS)
    ]


def _extract_embedding_from_represent_result(result):
    if not result:
        return None

    if isinstance(result, list):
        candidate = result[0]
    else:
        candidate = result

    if isinstance(candidate, dict):
        embedding = candidate.get("embedding")
        if embedding is not None:
            return np.asarray(embedding, dtype=np.float32)

    return None


def _compute_cosine_distance(left_embedding, right_embedding):
    left_norm = np.linalg.norm(left_embedding)
    right_norm = np.linalg.norm(right_embedding)
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0

    left_unit = left_embedding / left_norm
    right_unit = right_embedding / right_norm
    return float(1.0 - np.dot(left_unit, right_unit))


def load_face_database():
    face_database = []

    for img in get_face_images():
        path = os.path.join(FACES_PATH, img)
        name = os.path.splitext(img)[0]

        try:
            represent_result = DeepFace.represent(
                img_path=path,
                model_name=MODEL_NAME,
                enforce_detection=False,
                detector_backend="opencv",
            )
            embedding = _extract_embedding_from_represent_result(represent_result)
            if embedding is None:
                print(f"Skipping {name}: no embedding returned")
                continue

            face_database.append({"name": name, "path": path, "embedding": embedding})
        except Exception as error:
            print(f"Skipping {name}: embedding load failed ({error})")

    print(f"Loaded {len(face_database)} face embeddings")
    return face_database


def recognize_face_from_frame(frame, face_database):
    if not face_database:
        return None, None

    small_frame = cv2.resize(
        frame,
        (0, 0),
        fx=RECOGNITION_SCALE,
        fy=RECOGNITION_SCALE,
        interpolation=cv2.INTER_LINEAR,
    )

    try:
        represent_result = DeepFace.represent(
            img_path=small_frame,
            model_name=MODEL_NAME,
            enforce_detection=False,
            detector_backend="opencv",
        )
    except Exception:
        return None, None

    query_embedding = _extract_embedding_from_represent_result(represent_result)
    if query_embedding is None:
        return None, None

    best_match = None
    best_distance = None

    for candidate in face_database:
        distance = _compute_cosine_distance(query_embedding, candidate["embedding"])
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_match = candidate["name"]

    if best_match is None or best_distance is None or best_distance > FACE_MATCH_THRESHOLD:
        return None, best_distance

    return best_match, best_distance


def save_new_user_face(name, frame):
    path = os.path.join(FACES_PATH, f"{name}.jpg")
    cv2.imwrite(path, frame)
    print(f"Saved new user face: {path}")
    return path


def load_active_users():
    for row in read_attendance_rows():
        if row.get("status", "") == "LOGIN" and not row.get("logout_time", ""):
            login_time = row.get("login_time", "")
            if login_time:
                active_users[row.get("name", "")] = datetime.fromisoformat(login_time)


def append_login_row(name, login):
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, login.isoformat(timespec="seconds"), "", "LOGIN"])


def update_logout_row(name, logout):
    updated = False

    rows = read_attendance_rows()

    for row in reversed(rows):
        if row.get("name", "") == name and row.get("status", "") == "LOGIN" and not row.get("logout_time", ""):
            row["logout_time"] = logout.isoformat(timespec="seconds")
            row["status"] = "LOGOUT"
            updated = True
            break

    if updated:
        write_attendance_rows(rows)


def mark_login(name):
    now = datetime.now()
    active_users[name] = now
    append_login_row(name, now)
    print(f"{name} LOGIN at {now}")


def mark_logout(name):
    now = datetime.now()
    login_time = active_users[name]

    update_logout_row(name, now)
    active_users.pop(name, None)

    print(f"{name} LOGOUT at {now} after login at {login_time}")


def open_camera():
    for camera_index in (0, 1, 2):
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if camera.isOpened():
            print(f"Camera opened on index {camera_index}")
            return camera

        camera.release()

    return None


def main():
    ensure_attendance_csv()
    load_active_users()

    new_user_name = ""
    awaiting_new_user_name = False
    typed_new_user_name = ""
    face_database = load_face_database()
    cap = open_camera()
    daily_snapshot = build_daily_snapshot(CSV_PATH, active_users)
    last_dashboard_refresh = datetime.min
    frame_counter = 0
    last_recognized_name = None
    last_recognition_distance = None
    last_recognition_time = datetime.min

    if cap is None:
        print("Could not open webcam. Close other camera apps, check Windows camera permission, or try another camera.")
        raise SystemExit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera frame not available")
            break

        if awaiting_new_user_name:
            status_text = f"Type new user name: {typed_new_user_name} | Enter=save Esc=cancel"
            hand = False
            thumbs_up = False
        elif new_user_name:
            status_text = f"Press s to save face: {new_user_name}"
            hand = False
            thumbs_up = False
        else:
            hand, thumbs_up = detect_hand_status(frame)
            status_text = "Show hand to login | Press n for new user | Press r for report"

        if (datetime.now() - last_dashboard_refresh).total_seconds() >= 1.0:
            daily_snapshot = build_daily_snapshot(CSV_PATH, active_users)
            last_dashboard_refresh = datetime.now()

        if not awaiting_new_user_name and not new_user_name:
            frame_counter += 1
            if frame_counter % RECOGNITION_FRAME_SKIP == 0:
                recognized_name, recognition_distance = recognize_face_from_frame(frame, face_database)
                last_recognized_name = recognized_name
                last_recognition_distance = recognition_distance
                last_recognition_time = datetime.now()

            recognition_is_fresh = (
                last_recognized_name is not None
                and (datetime.now() - last_recognition_time).total_seconds() <= 1.5
            )

            if recognition_is_fresh:
                distance_text = "" if last_recognition_distance is None else f" ({last_recognition_distance:.2f})"
                status_text = f"{last_recognized_name} recognized{distance_text}"

                if hand and last_recognized_name not in active_users:
                    mark_login(last_recognized_name)
                    status_text = f"{last_recognized_name} LOGGED IN"

                if last_recognized_name in active_users:
                    login_time = active_users[last_recognized_name]
                    logged_in_for = datetime.now() - login_time

                    if thumbs_up and logged_in_for >= timedelta(hours=1):
                        mark_logout(last_recognized_name)
                        status_text = f"{last_recognized_name} LOGGED OUT"
                    elif thumbs_up:
                        remaining = timedelta(hours=1) - logged_in_for
                        minutes_left = max(1, int(remaining.total_seconds() // 60) + 1)
                        status_text = f"{last_recognized_name} logout after {minutes_left} min"
            elif frame_counter % RECOGNITION_FRAME_SKIP == 0:
                last_recognized_name = None
                last_recognition_distance = None
                status_text = "No matching face detected"

        if thumbs_up:
            gesture_text = "Thumbs up detected"
        elif hand:
            gesture_text = "Hand detected"
        else:
            gesture_text = "No hand"

        clean_frame = frame.copy()
        display_frame = frame.copy()
        cv2.putText(display_frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(display_frame, gesture_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        dashboard_lines = [
            f"Today logins: {daily_snapshot['login_events_today']}  logouts: {daily_snapshot['logout_events_today']}",
            f"Active: {daily_snapshot['active_sessions']}  Avg session: {daily_snapshot['average_completed_session']}",
        ]

        if daily_snapshot["longest_completed_session"]:
            longest = daily_snapshot["longest_completed_session"]
            dashboard_lines.append(f"Longest: {longest['name']} ({longest['duration']})")

        y_position = 120
        for line in dashboard_lines:
            cv2.putText(display_frame, line, (20, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
            y_position += 28

        cv2.imshow("Attendance System", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if awaiting_new_user_name:
            if key in (13, 10):
                new_user_name = clean_name(typed_new_user_name)
                typed_new_user_name = ""
                awaiting_new_user_name = False
                if not new_user_name:
                    print("Invalid name. Use letters, numbers, space, _ or -.")
            elif key in (8, 127):
                typed_new_user_name = typed_new_user_name[:-1]
            elif key == 27:
                typed_new_user_name = ""
                awaiting_new_user_name = False
            elif 32 <= key <= 126:
                typed_new_user_name += chr(key)

        if key == ord('s') and new_user_name:
            save_new_user_face(new_user_name, clean_frame)
            status_text = f"{new_user_name} saved"
            new_user_name = ""
            face_database = load_face_database()
            last_recognized_name = None
            last_recognition_distance = None

        if key == ord('n') and not new_user_name and not awaiting_new_user_name:
            awaiting_new_user_name = True
            typed_new_user_name = ""

        if key == ord('r'):
            snapshot, json_path, text_path = export_daily_report(CSV_PATH, active_users, REPORTS_PATH)
            daily_snapshot = snapshot
            last_dashboard_refresh = datetime.now()
            print(f"Saved report: {json_path}")
            print(f"Saved report: {text_path}")

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()