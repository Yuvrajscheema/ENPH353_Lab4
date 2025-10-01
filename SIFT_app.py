#!/usr/bin/env python3

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.uic import loadUi
import cv2
import sys
import numpy as np

##
# @class My_App
# @brief Main application window for SIFT-based template matching using PyQt5 and OpenCV.
#
# This application:
# - Captures frames from a webcam.
# - Lets the user load a template image.
# - Uses SIFT feature detection and FLANN-based matching.
# - Computes homography if sufficient matches are found.
# - Displays live camera feed in grayscale with overlays (bounding box or match lines).
#
class My_App(QtWidgets.QMainWindow):

    ##
    # @brief Constructor. Initializes UI, camera, and SIFT/FLANN.
    #
    def __init__(self):
        super(My_App, self).__init__()
        loadUi("./SIFT_app.ui", self)

        # Camera settings
        self._cam_id = 0          
        self._cam_fps = 12       
        self._is_cam_enabled = False 
        self._is_template_loaded = False 

        # Connect buttons
        self.browse_button.clicked.connect(self.SLOT_browse_button)
        self.toggle_cam_button.clicked.connect(self.SLOT_toggle_camera)

        # Initialize camera
        self._camera_device = cv2.VideoCapture(self._cam_id)
        self._camera_device.set(3, 320)   # Set width
        self._camera_device.set(4, 240)   # Set height

        # Timer for camera frames
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.SLOT_query_camera)
        self._timer.setInterval(int(1000 / self._cam_fps))

        # SIFT detector and FLANN matcher
        self.sift = cv2.SIFT_create()
        index_params = dict(algorithm=0, trees=5)
        search_params = dict()
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    ##
    # @brief Slot to browse and load a template image.
    #
    # Opens a QFileDialog to select a template image. The template is stored
    # in grayscale and SIFT keypoints/descriptors are computed.
    #
    def SLOT_browse_button(self):
        dlg = QtWidgets.QFileDialog()
        dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        if dlg.exec_():
            self.template_path = dlg.selectedFiles()[0]

        pixmap = QtGui.QPixmap(self.template_path)
        self.template_label.setPixmap(pixmap)
        print("Loaded template image file: " + self.template_path)

        # Load template in grayscale for SIFT
        self.template_img = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
        self.template_kp, self.template_des = self.sift.detectAndCompute(self.template_img, None)
        self.template_shape = self.template_img.shape  # (height, width)
        self._is_template_loaded = True

    ##
    # @brief Convert an OpenCV image (BGR) to QPixmap for display in QLabel.
    # @param cv_img OpenCV image (numpy array).
    # @return QPixmap converted image.
    #
    def convert_cv_to_pixmap(self, cv_img):
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        height, width, channel = cv_img.shape
        bytesPerLine = channel * width
        q_img = QtGui.QImage(cv_img.data, width, height, bytesPerLine, QtGui.QImage.Format_RGB888)
        return QtGui.QPixmap.fromImage(q_img)

    ##
    # @brief Slot to process and display camera frames.
    #
    # Captures a frame from the camera, converts it to grayscale for display,
    # and runs SIFT-based template matching. If sufficient matches are found,
    # computes homography and draws the bounding box. Otherwise, shows match lines.
    #
    def SLOT_query_camera(self):
        ret, frame = self._camera_device.read()
        if not ret:
            return

        # Convert live feed to grayscale (displayed in 3 channels so colors can overlay)
        grayframe = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display_frame = cv2.cvtColor(grayframe, cv2.COLOR_GRAY2BGR)

        if self._is_template_loaded and self.template_des is not None:
            # Detect and compute features of the grayscale frame
            kp_grayframe, desc_grayframe = self.sift.detectAndCompute(grayframe, None)

            if desc_grayframe is not None and len(kp_grayframe) > 0:
                # Feature matching with FLANN
                matches = self.flann.knnMatch(self.template_des, desc_grayframe, k=2)

                # Apply ratio test to filter good matches
                good_points = []
                for m, n in matches:
                    if m.distance < 0.6 * n.distance:
                        good_points.append(m)

                # Compute homography if enough matches
                if len(good_points) >= 4:
                    query_pts = np.float32([self.template_kp[m.queryIdx].pt for m in good_points]).reshape(-1, 1, 2)
                    train_pts = np.float32([kp_grayframe[m.trainIdx].pt for m in good_points]).reshape(-1, 1, 2)
                    matrix, mask = cv2.findHomography(query_pts, train_pts, cv2.RANSAC, 5.0)
                    matches_mask = mask.ravel().tolist()

                    if matrix is not None:
                        # Perspective transform
                        h, w = self.template_shape
                        pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
                        dst = cv2.perspectiveTransform(pts, matrix)
                        # Draw homography outline on grayscale display frame
                        display_frame = cv2.polylines(display_frame, [np.int32(dst)], True, (255, 0, 0), 3)

                # Draw matches if homography fails or for visualization
                if len(good_points) < 4 or matrix is None:
                    display_frame = cv2.drawMatches(
                        self.template_img, self.template_kp, display_frame, kp_grayframe, good_points,
                        None, matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                    )

        # Convert the modified camera frame to QPixmap and display
        pixmap = self.convert_cv_to_pixmap(display_frame)
        self.live_image_label.setPixmap(pixmap)

    ##
    # @brief Slot to toggle the camera on/off.
    #
    # Starts or stops the QTimer controlling the camera feed.
    #
    def SLOT_toggle_camera(self):
        if self._is_cam_enabled:
            self._timer.stop()
            self._is_cam_enabled = False
            self.toggle_cam_button.setText("&Enable camera")
        else:
            self._timer.start()
            self._is_cam_enabled = True
            self.toggle_cam_button.setText("&Disable camera")

##
# @brief Application entry point.
#
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    myApp = My_App()
    myApp.show()
    sys.exit(app.exec_())

