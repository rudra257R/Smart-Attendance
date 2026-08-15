from flask import Flask, render_template, request, redirect, url_for, session, Response
import cv2
import os
import mysql.connector
from mysql.connector import Error
from datetime import datetime
import numpy as np
import time

app = Flask(__name__)
app.secret_key = "smart_attendance_secret_key"

# ============================================================
# CONFIGURATION
# ============================================================

MYSQL_HOST = "localhost"
MYSQL_USER = "root"
MYSQL_PASSWORD = "root"       # <-- CHANGE THIS if your MySQL password is different
MYSQL_DATABASE = "smart_attendance"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

camera = None
camera_running = False

recognizer = None
label_names = {}

last_attendance = {}


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db():
    """
    Connect to MySQL database.
    """
    return mysql.connector.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE,
        autocommit=False
    )


# ============================================================
# DATABASE SETUP
# ============================================================

def setup_database():

    connection = None
    cursor = None

    try:
        # First connect WITHOUT selecting database
        connection = mysql.connector.connect(
            host=MYSQL_HOST,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD
        )

        cursor = connection.cursor()

        cursor.execute(
            "CREATE DATABASE IF NOT EXISTS smart_attendance"
        )

        cursor.close()
        connection.close()

        # Connect to database
        connection = get_db()

        # IMPORTANT:
        # buffered=True prevents "Unread result found"
        cursor = connection.cursor(buffered=True)

        # ----------------------------------------------------
        # STUDENT TABLE
        # ----------------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS student (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(100) NOT NULL UNIQUE,
                roll_no VARCHAR(50),
                email VARCHAR(150)
            )
        """)

        # ----------------------------------------------------
        # ATTENDANCE TABLE
        # ----------------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id INT NOT NULL,
                name VARCHAR(100) NOT NULL,
                attendance_date DATE NOT NULL,
                attendance_time TIME NOT NULL,

                FOREIGN KEY (student_id)
                REFERENCES student(id)
                ON DELETE CASCADE
            )
        """)

        connection.commit()

        print("MySQL database and tables are ready.")

    except Error as e:

        print("MySQL setup error:", e)

    finally:

        if cursor is not None:
            try:
                cursor.close()
            except:
                pass

        if connection is not None:
            try:
                connection.close()
            except:
                pass


# ============================================================
# SYNCHRONIZE DATASET STUDENTS WITH MYSQL
# ============================================================

def sync_students_to_database():

    if not os.path.exists(DATASET_DIR):
        print("Dataset folder not found.")
        return

    connection = None
    cursor = None

    try:

        connection = get_db()

        cursor = connection.cursor(
            buffered=True,
            dictionary=True
        )

        for student_name in os.listdir(DATASET_DIR):

            student_folder = os.path.join(
                DATASET_DIR,
                student_name
            )

            if not os.path.isdir(student_folder):
                continue

            student_name = student_name.strip()

            if not student_name:
                continue

            cursor.execute(
                "SELECT id FROM student WHERE name = %s",
                (student_name,)
            )

            existing = cursor.fetchone()

            if existing is None:

                cursor.execute(
                    """
                    INSERT INTO student
                    (name, roll_no, email)
                    VALUES (%s, %s, %s)
                    """,
                    (
                        student_name,
                        "",
                        ""
                    )
                )

                print(
                    f"Added student to MySQL: {student_name}"
                )

        connection.commit()

        print("Student synchronization completed.")

    except Error as e:

        print("Student synchronization error:", e)

        if connection:
            connection.rollback()

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# TRAIN FACE RECOGNIZER
# ============================================================

def train_faces():

    global recognizer
    global label_names

    recognizer = None
    label_names = {}

    print()
    print("===================================")
    print("Loading face dataset...")
    print("===================================")

    if not os.path.exists(DATASET_DIR):

        print("ERROR: dataset folder not found.")
        print(DATASET_DIR)
        return

    try:

        recognizer = cv2.face.LBPHFaceRecognizer_create()

    except AttributeError:

        print()
        print("ERROR: LBPH recognizer is unavailable.")
        print()
        print("Install:")
        print("pip install opencv-contrib-python")
        print()

        recognizer = None
        return

    faces = []
    labels = []

    current_label = 0

    # Sort folders for stable labels
    student_folders = sorted(
        os.listdir(DATASET_DIR)
    )

    for student_name in student_folders:

        student_folder = os.path.join(
            DATASET_DIR,
            student_name
        )

        if not os.path.isdir(student_folder):
            continue

        label_names[current_label] = student_name

        print()
        print(f"Student: {student_name}")

        image_count = 0

        image_files = sorted(
            os.listdir(student_folder)
        )

        for filename in image_files:

            if not filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                continue

            file_path = os.path.join(
                student_folder,
                filename
            )

            image = cv2.imread(file_path)

            if image is None:

                print(
                    f"Could not read: {filename}"
                )

                continue

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            detected_faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80)
            )

            if len(detected_faces) == 0:

                print(
                    f"No face found: {filename}"
                )

                continue

            # Largest face
            x, y, w, h = max(
                detected_faces,
                key=lambda r: r[2] * r[3]
            )

            face = gray[
                y:y + h,
                x:x + w
            ]

            faces.append(face)
            labels.append(current_label)

            image_count += 1

            print(
                f"Loaded: {filename}"
            )

        print(
            f"Usable face images: {image_count}"
        )

        current_label += 1

    if len(faces) == 0:

        print()
        print("ERROR: No usable face images found.")
        print()
        recognizer = None
        return

    recognizer.train(
        faces,
        np.array(labels)
    )

    print()
    print("===================================")
    print(
        f"Total face images loaded: {len(faces)}"
    )
    print(
        f"Students: {len(label_names)}"
    )
    print(
        "Face recognizer trained successfully."
    )
    print("===================================")
    print()


# ============================================================
# MARK ATTENDANCE
# ============================================================

def mark_attendance(student_name):

    today = datetime.now().date()

    # Prevent repeated database requests
    if student_name in last_attendance:

        if last_attendance[student_name] == today:
            return

    connection = None
    cursor = None

    try:

        connection = get_db()

        cursor = connection.cursor(
            buffered=True,
            dictionary=True
        )

        # ----------------------------------------------------
        # FIND STUDENT
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT id, name
            FROM student
            WHERE name = %s
            LIMIT 1
            """,
            (student_name,)
        )

        student = cursor.fetchone()

        # ----------------------------------------------------
        # CREATE STUDENT IF NOT FOUND
        # ----------------------------------------------------

        if student is None:

            cursor.execute(
                """
                INSERT INTO student
                (name, roll_no, email)
                VALUES (%s, %s, %s)
                """,
                (
                    student_name,
                    "",
                    ""
                )
            )

            student_id = cursor.lastrowid

        else:

            student_id = student["id"]

        # ----------------------------------------------------
        # CHECK TODAY'S ATTENDANCE
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT id
            FROM attendance
            WHERE student_id = %s
            AND attendance_date = %s
            LIMIT 1
            """,
            (
                student_id,
                today
            )
        )

        already_present = cursor.fetchone()

        # ----------------------------------------------------
        # INSERT ATTENDANCE
        # ----------------------------------------------------

        if already_present is None:

            now = datetime.now()

            cursor.execute(
                """
                INSERT INTO attendance
                (
                    student_id,
                    name,
                    attendance_date,
                    attendance_time
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    student_id,
                    student_name,
                    now.date(),
                    now.time()
                )
            )

            connection.commit()

            print()
            print(
                "ATTENDANCE MARKED:",
                student_name,
                now.strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            )
            print()

        else:

            connection.commit()

        last_attendance[student_name] = today

    except Error as e:

        print(
            "Attendance MySQL error:",
            e
        )

        if connection:
            connection.rollback()

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# CAMERA FRAME GENERATOR
# ============================================================

def generate_frames():

    global camera
    global camera_running

    # Windows camera backend
    camera = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():

        print("ERROR: Camera could not be opened.")

        camera_running = False

        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )

    camera_running = True

    print("Camera started.")

    try:

        while camera_running:

            success, frame = camera.read()

            if not success:
                break

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            detected_faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80)
            )

            for (x, y, w, h) in detected_faces:

                name = "Unknown"
                confidence_text = ""

                if (
                    recognizer is not None
                    and len(label_names) > 0
                ):

                    face = gray[
                        y:y + h,
                        x:x + w
                    ]

                    try:

                        label, confidence = (
                            recognizer.predict(face)
                        )

                        # Lower LBPH value = better match
                        if confidence < 75:

                            name = label_names.get(
                                label,
                                "Unknown"
                            )

                            confidence_text = (
                                f"{int(confidence)}"
                            )

                            mark_attendance(
                                name
                            )

                        else:

                            name = "Unknown"

                            confidence_text = (
                                f"{int(confidence)}"
                            )

                    except Exception as e:

                        print(
                            "Recognition error:",
                            e
                        )

                # ------------------------------------------------
                # BOX COLOR
                # ------------------------------------------------

                if name != "Unknown":

                    box_color = (
                        0,
                        255,
                        0
                    )

                else:

                    box_color = (
                        0,
                        0,
                        255
                    )

                # ------------------------------------------------
                # FACE RECTANGLE
                # ------------------------------------------------

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    box_color,
                    2
                )

                # ------------------------------------------------
                # NAME BACKGROUND
                # ------------------------------------------------

                cv2.rectangle(
                    frame,
                    (x, y + h - 35),
                    (x + w, y + h),
                    box_color,
                    cv2.FILLED
                )

                # ------------------------------------------------
                # NAME
                # ------------------------------------------------

                cv2.putText(
                    frame,
                    name,
                    (x + 5, y + h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2
                )

                # ------------------------------------------------
                # CONFIDENCE
                # ------------------------------------------------

                if confidence_text:

                    cv2.putText(
                        frame,
                        confidence_text,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        box_color,
                        2
                    )

            # ----------------------------------------------------
            # TITLE
            # ----------------------------------------------------

            cv2.putText(
                frame,
                "Smart Attendance - Face Recognition",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # ----------------------------------------------------
            # ENCODE JPEG
            # ----------------------------------------------------

            ret, buffer = cv2.imencode(
                ".jpg",
                frame
            )

            if not ret:
                continue

            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

            time.sleep(0.01)

    finally:

        if camera is not None:

            camera.release()

            camera = None

        camera_running = False

        print("Camera stopped.")


# ============================================================
# LOGIN
# ============================================================

@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        if (
            username == "admin"
            and password == "admin123"
        ):

            session["logged_in"] = True

            return redirect(
                url_for("dashboard")
            )

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template(
        "login.html"
    )


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/dashboard")
def dashboard():

    if not session.get("logged_in"):

        return redirect(
            url_for("login")
        )

    connection = None
    cursor = None

    total_students = 0
    present_today = 0
    absent_today = 0

    try:

        connection = get_db()

        cursor = connection.cursor(
            buffered=True
        )

        # Total students
        cursor.execute(
            "SELECT COUNT(*) FROM student"
        )

        total_students = cursor.fetchone()[0]

        # Present today
        cursor.execute(
            """
            SELECT COUNT(DISTINCT student_id)
            FROM attendance
            WHERE attendance_date = CURDATE()
            """
        )

        present_today = cursor.fetchone()[0]

        absent_today = max(
            total_students - present_today,
            0
        )

    except Error as e:

        print(
            "Dashboard MySQL Error:",
            e
        )

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()

    return render_template(
        "dashboard.html",
        total_students=total_students,
        present_today=present_today,
        absent_today=absent_today
    )


# ============================================================
# CAMERA PAGE
# ============================================================

@app.route("/camera")
def camera():

    if not session.get("logged_in"):

        return redirect(
            url_for("login")
        )

    return render_template(
        "camera.html"
    )


# ============================================================
# VIDEO FEED
# ============================================================

@app.route("/video_feed")
def video_feed():

    if not session.get("logged_in"):

        return redirect(
            url_for("login")
        )

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# ============================================================
# ATTENDANCE
# ============================================================

@app.route("/attendance")
def attendance():

    if not session.get("logged_in"):

        return redirect(
            url_for("login")
        )

    connection = None
    cursor = None

    records = []

    try:

        connection = get_db()

        cursor = connection.cursor(
            buffered=True,
            dictionary=True
        )

        cursor.execute(
            """
            SELECT
                name,
                attendance_date,
                attendance_time
            FROM attendance
            ORDER BY
                attendance_date DESC,
                attendance_time DESC
            """
        )

        records = cursor.fetchall()

    except Error as e:

        print(
            "Attendance page MySQL Error:",
            e
        )

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()

    return render_template(
        "attendance.html",
        records=records
    )


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    global camera_running
    global camera

    camera_running = False

    if camera is not None:

        camera.release()

        camera = None

    session.clear()

    return redirect(
        url_for("login")
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print()
    print("===================================")
    print("       SMART ATTENDANCE SYSTEM")
    print("===================================")
    print("Login    : admin")
    print("Password : admin123")
    print("===================================")
    print()

    # 1. Setup MySQL
    setup_database()

    # 2. Add dataset students to MySQL
    sync_students_to_database()

    # 3. Train face recognition
    train_faces()

    print()
    print("===================================")
    print("Starting Flask server...")
    print("===================================")
    print("Open:")
    print("http://127.0.0.1:5000")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )