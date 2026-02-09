import os
from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
from predictor import check

author = 'Rohan Rodrigues'

app = Flask(__name__, static_folder="images")
APP_ROOT = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(APP_ROOT, 'images')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/')
@app.route('/index')
def index():
    return render_template('upload.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return "No file part in request", 400

    file = request.files['file']
    if file.filename == '':
        return "No file selected", 400

    # Secure the filename
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    print(f"Saved file to: {file_path}")

    # Predict tumor
    status, confidence = check(filename)

    # Render complete.html
    return render_template(
        'complete.html',
        image_name=filename,
        predvalue=status,  # True if tumor, False if not
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(port=4555, debug=True)
