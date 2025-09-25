from flask import Flask, render_template, request, redirect, url_for, send_file, flash
import os
from datetime import datetime
from run_prediction import load_model_and_predict
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from textwrap import wrap


app = Flask(__name__)
app.secret_key = 'secretkey'

UPLOAD_FOLDER = 'static/uploads'
REPORT_PATH = 'static/report.pdf'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Temporary patient data store
patient_data = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'xray' not in request.files or request.files['xray'].filename == '':
        flash("Please upload an X-ray image.")
        return redirect(url_for('index'))

    # Save uploaded image
    file = request.files['xray']
    filename = datetime.now().strftime('%Y%m%d%H%M%S_') + file.filename
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    # Get patient data from form
    name = request.form.get('name')
    gender = request.form.get('gender')
    dob = request.form.get('dob')

    if not name or not gender or not dob:
        flash("Missing patient information.")
        return redirect(url_for('index'))

    try:
        predicted_class, gradcam_path = load_model_and_predict(file_path)
    except Exception as e:
        flash(f"Prediction failed: {str(e)}")
        return redirect(url_for('index'))

    # Store everything in global variable
    patient_data.update({
        'name': name,
        'gender': gender,
        'dob': dob,
        'xray_path': file_path,
        'prediction': predicted_class,
        'gradcam_path': gradcam_path,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })

    return render_template('result.html',
                           predicted_class=predicted_class,
                           gradcam_path=gradcam_path)

@app.route('/download_report')
def download_report():
    required_keys = ['name', 'gender', 'dob', 'prediction', 'timestamp']
    if not all(k in patient_data for k in required_keys):
        flash("Please complete all steps before downloading the report.")
        return redirect(url_for('index'))

    try:
        generate_report(patient_data)
        return send_file(REPORT_PATH, as_attachment=True)
    except Exception as e:
        flash(f"Failed to generate report: {str(e)}")
        return redirect(url_for('index'))

def generate_report(data):
    c = canvas.Canvas(REPORT_PATH, pagesize=letter)
    width, height = letter

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 50, "🦴 OsteoDetect AI Diagnostic Report")
    c.setLineWidth(1)
    c.line(50, height - 55, width - 50, height - 55)

    # Timestamp
    c.setFont("Helvetica", 10)
    c.drawRightString(width - 50, height - 70, f"Generated on: {data.get('timestamp', '')}")

    # Patient Info Section
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 100, "Patient Information")

    c.setFont("Helvetica", 12)
    c.drawString(60, height - 120, f"Name           : {data.get('name', 'N/A')}")
    c.drawString(60, height - 140, f"Gender         : {data.get('gender', 'N/A')}")
    c.drawString(60, height - 160, f"Date of Birth  : {data.get('dob', 'N/A')}")

    # Diagnosis Section
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 200, "Diagnosis Result")

    c.setFont("Helvetica", 12)
    c.drawString(60, height - 220, f"Detected Condition : {data.get('prediction', 'N/A')}")

    # Observations
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 260, "AI Observations")

    c.setFont("Helvetica", 11)
    observations = "The AI model analyzed the knee X-ray and found visual indications consistent with the detected condition above. This is a screening-level interpretation only."
    text_object = c.beginText(60, height - 280)
    text_object.setFont("Helvetica", 11)
    for line in observations.split('. '):
        text_object.textLine(line.strip() + '.')
    c.drawText(text_object)

    # Improved Image Drawing
    def draw_image_scaled(c, path, x_center, y_top, max_w=250, max_h=250):
        try:
            img = ImageReader(path)
            orig_w, orig_h = img.getSize()
            scale = min(max_w / orig_w, max_h / orig_h)
            draw_w, draw_h = orig_w * scale, orig_h * scale
            x = x_center - draw_w / 2  # center horizontally
            y = y_top - draw_h         # top-aligned
            c.drawImage(img, x, y, width=draw_w, height=draw_h)
        except Exception as e:
            print(f"Could not draw image {path}:", e)

    # Set image top starting Y position
    # Image section headers
    c.setFont("Helvetica-Bold", 12)
    image_y_top = height - 360  # move slightly up if needed

    c.drawCentredString(width / 4, image_y_top + 10, "Uploaded X-ray Image")
    c.drawCentredString((3 * width) / 4, image_y_top + 10, "Model Grad-CAM Highlight")

    # Draw the images centered and large
    if 'xray_path' in data:
        draw_image_scaled(c, data['xray_path'], width / 4, image_y_top, max_w=250, max_h=250)

    if 'gradcam_path' in data:
        draw_image_scaled(c, data['gradcam_path'], (3 * width) / 4, image_y_top, max_w=250, max_h=250)



    from textwrap import wrap

    # Disclaimer
    c.setFont("Helvetica-Oblique", 10)
    disclaimer_text = (
        "This report is generated by the OsteoDetect AI system and is intended solely for "
        "educational and preliminary screening purposes. It should not be used as a substitute "
        "for a certified medical diagnosis. Please consult a qualified physician."
    )

    # Shift disclaimer higher (from y=90 to y=110 for more spacing)
    text_object = c.beginText(50, 110)
    text_object.setFont("Helvetica-Oblique", 10)
    wrapped_lines = wrap(disclaimer_text, width=95)
    for line in wrapped_lines:
        text_object.textLine(line)
    c.drawText(text_object)

    # Footer pushed down to bottom
    c.setFont("Helvetica", 9)
    c.drawCentredString(width / 2, 40, "© 2025 OsteoDetect | AI Diagnostic Assistance Tool")

    c.save()


if __name__ == '__main__':
    app.run(debug=True)
