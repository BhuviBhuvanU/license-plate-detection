import cv2
import numpy as np

# Load the pre-trained cascade classifier for Russian license plates
plat_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")

# Open the video file
video = cv2.VideoCapture('Data/vid.mp4')

# Check if the video file was opened successfully
if not video.isOpened():
    print('Error Reading Video')
    exit()

# Create a named window and set it to fullscreen
cv2.namedWindow('Video', cv2.WINDOW_NORMAL)
# cv2.setWindowProperty('Video', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = video.read()

    # Break the loop if there are no more frames to read
    if not ret:
        break

    # Convert the frame to grayscale
    gray_video = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect license plates in the grayscale frame
    plates = plat_detector.detectMultiScale(gray_video, scaleFactor=1.2, minNeighbors=5, minSize=(25, 25))

    # Clear the area where the resized license plate will be displayed
    frame_height, frame_width, _ = frame.shape
    max_plate_height, max_plate_width = 50, 100  # Assuming maximum size of resized plate is (50, 100)
    right_edge_x = frame_width - max_plate_width - 10  # 10 pixels padding from the right edge
    right_edge_y = 10  # 10 pixels padding from the top edge
    frame[right_edge_y:right_edge_y + max_plate_height, right_edge_x:right_edge_x + max_plate_width] = (0, 0, 0)

    # Process each detected license plate
    for (x, y, w, h) in plates:
        # Draw a rectangle around the detected license plate
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Extract the license plate region
        plate_roi = frame[y:y + h, x:x + w]

        # Blur the region of the license plate
        frame[y:y + h, x:x + w] = cv2.blur(frame[y:y + h, x:x + w], ksize=(1, 1))

        # Resize the extracted license plate region to a smaller size
        plate_resized = cv2.resize(plate_roi, (w // 2, h // 2))

        # Determine the position on the right side to place the resized license plate
        resized_plate_height, resized_plate_width, _ = plate_resized.shape

        # Adjust the placement to fit within the predefined area
        if resized_plate_width > max_plate_width:
            resized_plate_width = max_plate_width
        if resized_plate_height > max_plate_height:
            resized_plate_height = max_plate_height

        # Place the resized license plate on the right side of the frame
        frame[right_edge_y:right_edge_y + resized_plate_height,
        right_edge_x:right_edge_x + resized_plate_width] = plate_resized[:resized_plate_height, :resized_plate_width]

        # Add a label 'License Plate' above the detected license plate
        cv2.putText(frame, 'License Plate', (x - 3, y - 3), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 0, 255), 1)

        # Add measurements (width x height) on the frame
        cv2.putText(frame, f'{w}x{h}', (x, y - 20), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 0), 1)

    # Display the processed frame
    cv2.imshow('Video', frame)

    # Break the loop if the 'q' key is pressed
    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

# Release the video capture object and close all OpenCV windows
video.release()
cv2.destroyAllWindows()
