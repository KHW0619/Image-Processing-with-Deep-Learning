"""
@ Deep Learning & Image Processing  by Young-Keun Kim - Handong Global University

Author          : HeeWon Kim
Created         : 2026/04/21
Modified        :
Language/ver	: Python
Course		    : Deep Learning & Image Processing

Description     : LAB_Tension_Detection_of_Rolling_Metal_Sheet

"""
import numpy as np
import cv2 as cv
from scipy.optimize import curve_fit

# --------------------------------- Functions ----------------------------------- #
# function for curve fitting
def func(x, a, b, c):
    return a * x * x + b * x + c

# preprocess image
def image_preprocessing(src_img):
    # make mask to set ROI
    mask = np.zeros_like(src_img)
    mask[src_img.shape[0] // 2:, :src_img.shape[1] // 4 - 20] = 255
    mask = cv.cvtColor(mask, cv.COLOR_BGR2GRAY)
    # gray scale
    _, _, red_img = cv.split(src_img)
    # blur
    blur_img = cv.bilateralFilter(red_img, 5, 60.0, 60.0)
    # canny
    canny_img = cv.Canny(blur_img, 60, 80)
    # set ROI
    ROI_img = canny_img & mask

    return ROI_img

# contour image
def image_contouring(src_img):
    # find contour
    contours, _ = cv.findContours(src_img, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    contour_img = cv.cvtColor(src_img, cv.COLOR_GRAY2BGR)
    
    x = []
    y = []

    for idx in range(len(contours)):
        _, _, width, height = cv.boundingRect(contours[idx])

        # contour thresholding and save to new list
        if len(contours[idx]) > 100 and width*height > 500:
            cv.drawContours(contour_img, contours, idx, (255,0,0))
            x.extend(contours[idx][:, 0, 0])
            y.extend(contours[idx][:, 0, 1])
    
    return x, y

# curve fit line
def line_curve_fitting(x_all, y_all, src_img):
    pts_list = []

    # save contour data as array
    x_data = np.array(x_all)
    y_data = np.array(y_all)

    # second-order polynomial fitting
    popt, _ = curve_fit(func, x_data, y_data)

    # generate fitted data
    x_plot = np.linspace(0, src_img.shape[1] - 1, src_img.shape[1])
    y_plot = func(x_plot, *popt)

    # make data as points array
    for i in range(len(x_plot)):
        x = int(x_plot[i])
        y = int(y_plot[i])
        pts_list.append([x, y])
    pts = np.array(pts_list, np.int32)

    # calculate peak point
    y_peak = int(func(- popt[1]/(2*popt[0]), *popt))

    return y_peak, pts

# check tension level
def checking_tension_level(src_img):
    # set level and draw standard line
    level_2 = src_img.shape[0] - 250
    level_3 = src_img.shape[0] - 120
    cv.line(src_img, (0, level_2), (src_img.shape[1] - 1, level_2), (0, 255, 0), 2)
    cv.line(src_img, (0, level_3), (src_img.shape[1] - 1, level_3), (0, 255, 0), 2)

    # save level information
    if y_peak > level_3:
        level = 3
    elif y_peak > level_2:
        level = 2
    else:
        level = 1

    return level

# print data
def data_printing(src_img, pts, level):
    cv.polylines(src_img, [pts], False, (0, 255, 0), 3)

    tension_text = f"Tension level: Level {level}"
    score_text = f"Score: {y_peak}[px]"
    cv.putText(src_img, tension_text, (50, 100), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv.putText(src_img, score_text, (50, 150), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

# ----------------------------------- Main -------------------------------------- #
video = cv.VideoCapture("LAB3_Video.mp4")

# ---------------------------------- open video ---------------------------------- #
while video.isOpened():
    check, source_img = video.read()
    if not check:
        print("Frame is done")
        break
    result_img = source_img.copy()    

    # ---------- image preprocessing ----------- #
    preprocess_img = image_preprocessing(source_img)

    # ------------ image contouring ------------- #
    x_all, y_all = image_contouring(preprocess_img)

    # ----------- line curve fitting ------------ #
    y_peak, points = line_curve_fitting(x_all, y_all, preprocess_img)

    # ---------- check tension level ----------- #
    checked_LV = checking_tension_level(result_img)

    # --------------- print data ---------------- #
    data_printing(result_img, points, checked_LV)

    # --------------- show images ---------------- #
    cv.imshow('Final Result', result_img)

    # if video ends or 'esc' pressed, end while()  #
    if cv.waitKey(25) & 0xFF == 27:
        print("quit video")
        break

# --------------- Close step ----------------- #
video.release()
cv.destroyAllWindows()
