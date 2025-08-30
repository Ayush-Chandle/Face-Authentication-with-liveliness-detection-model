from flask import Flask, render_template, Response, redirect, url_for, request
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
import numpy as np
import face_recognition
import cv2
import math
import dlib
import numpy as np
import os
import json
from flask_cors import CORS
from sqlalchemy.exc import IntegrityError
from sklearn.metrics import accuracy_score, classification_report

#Creating Flask app
app = Flask(__name__)
CORS(app)

# Configure the database connection URI
app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://postgres:Ayush113@localhost:5432/FaceKey'

db = SQLAlchemy(app)


# user table
class User(db.Model):
    name = db.Column(db.String(100), nullable = False)
    regNum = db.Column(db.String(20), primary_key=True)
    password = db.Column(db.String(100), nullable=False)
    image_path = db.Column(db.String(255), nullable=False)

    def __repr__(self):
        return f'<User {self.name} {self.regNo}>'
    
with app.app_context():
    db.create_all()




# blink detection settings
#5.7
BLINK_RATIO_THRESHOLD = 5

def midpoint(point1, point2):
    return (point1.x + point2.x) / 2, (point1.y + point2.y) / 2

def euclidean_distance(point1, point2):
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def get_blink_ratio(eye_points, facial_landmarks):
    corner_left = (facial_landmarks.part(eye_points[0]).x, facial_landmarks.part(eye_points[0]).y)
    corner_right = (facial_landmarks.part(eye_points[3]).x, facial_landmarks.part(eye_points[3]).y)
    center_top = midpoint(facial_landmarks.part(eye_points[1]), facial_landmarks.part(eye_points[2]))
    center_bottom = midpoint(facial_landmarks.part(eye_points[5]), facial_landmarks.part(eye_points[4]))
    horizontal_length = euclidean_distance(corner_left, corner_right)
    vertical_length = euclidean_distance(center_top, center_bottom)
    ratio = horizontal_length / vertical_length
    return ratio

#-----Step 3: Face detection with dlib-----
detector = dlib.get_frontal_face_detector()

#-----Step 4: Detecting Eyes using landmarks in dlib-----
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
left_eye_landmarks = [36, 37, 38, 39, 40, 41]
right_eye_landmarks = [42, 43, 44, 45, 46, 47]


@app.route('/')
def index():
    return render_template("index.html")

@app.route('/register')
def register():
    return render_template("register.html")

@app.route('/camera')
def camera():
    return render_template("camera.html")

    
@app.route('/authenticate', methods=['GET', 'POST'])
def authenticate():
    if request.method == 'POST':
        name = request.form['name']
        regNum = request.form['regNum']
        password = request.form['password']

        # Query the database to find the user by registration number
        user = User.query.filter_by(regNum=regNum).first()

        if user:
            # Check if the password matches
            if user.password == password and user.name == name:
                # Authentication successful, redirect to a protected route
                return ("<h1>Authentcation Successfull</h1>")
            else:
                # Password incorrect
                print("Incorrect password or name")
                return redirect('/')
        else:
            # User with the provided registration number does not exist
            print("User not found")
            return redirect('/')

    return render_template('login.html')


@app.route('/matchFace')
def matchFace():
    # Fetch all registered users from the database
    users = User.query.all()

    infos = []
    for user in users:
        info = {
            "name": user.name,
            "RegNo": user.regNum,
            "password": user.password,
            "image_path": user.image_path
        }
        infos.append(info)

    # Initialize webcam
    video_capture = cv2.VideoCapture(0)

    # Encode known faces from the database
    known_face_encodings = []
    known_face_names = []
    for info in infos:
        image = face_recognition.load_image_file(info['image_path'])
        face_encoding = face_recognition.face_encodings(image)[0]

        known_face_encodings.append(face_encoding)
        known_face_names.append(info["name"])

    # Initialize variables
    face_locations = []
    face_encodings = []
    face_names = []
    process_this_frame = True

    # Initialize `y_true` and `y_pred`
    y_true = []  # Ground truth labels
    y_pred = []  # Predicted labels

    while True:
        # Capture frame from webcam
        ret, frame = video_capture.read()

        if not ret:
            print("Failed to capture video frame.")
            break

        if process_this_frame:
            # Resize for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Detect faces and encode them
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                # Compare detected face with known faces
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]
                        face_names.append(name)

                        # Update `y_true` and `y_pred`
                        y_true.append(1)  # Ground truth: Face matches a registered user
                        y_pred.append(1)  # Prediction: Model also predicts a match
                    else:
                        face_names.append("Unknown")

                        # Update `y_true` and `y_pred`
                        y_true.append(1)  # Ground truth: A face exists
                        y_pred.append(0)  # Prediction: Model predicts no match
                else:
                    face_names.append("Unknown")

                    # Update `y_true` and `y_pred`
                    y_true.append(1)  # Ground truth: A face exists
                    y_pred.append(0)  # Prediction: Model predicts no match

        process_this_frame = not process_this_frame

        # Display results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw a rectangle around the face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

            # Label the face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Show the video stream with labels
        cv2.imshow('Video', frame)

        # Break if 'q' is pressed or if a face is matched
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release video capture
    video_capture.release()
    cv2.destroyAllWindows()

    # Compute evaluation metrics
    if len(y_true) > 0 and len(y_pred) > 0:
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=["Unknown", "Known"])

        print("Accuracy:", accuracy)
        print("Classification Report:")
        print(report)

        return {
            "Accuracy": accuracy,
            "Classification_Report": report
        }
    else:
        print("No faces detected or insufficient data to calculate metrics.")
        return {
            "Error": "No data available for evaluation."
        }



UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        name = request.form['name']
        regNum = request.form['regNum']
        password = request.form['password']
        image_file = request.files['image']

        # Check if a user with the same regNum already exists
        existing_user = User.query.filter_by(regNum=regNum).first()
        if existing_user:
            return 'User with the same registration number already exists'

        
        # Rename the image file to regNum.jpg
        filename = secure_filename(regNum + '.jpg')
        image_file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))

        # Store the form data in the database
        try:
            user = User(name=name, regNum=regNum, password=password, image_path=os.path.join(app.config['UPLOAD_FOLDER'], filename))
            db.session.add(user)
            db.session.commit()
            return 'Form data and image uploaded successfully'
        except IntegrityError:
            db.session.rollback()
            # If an IntegrityError occurs, it means that the same image_path already exists
            return 'Image with the same name already exists'
        except Exception as e:
            return f'Error: {str(e)}'


    return render_template('upload.html')

if __name__ == "__main__":
    app.run(debug=True)