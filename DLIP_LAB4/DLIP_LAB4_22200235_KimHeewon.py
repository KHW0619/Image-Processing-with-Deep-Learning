"""
@ Deep Learning & Image Processing  by Young-Keun Kim - Handong Global University

Author          : HeeWon Kim
Created         : 2026/06/02
Modified        :
Language/ver	: Python
Course		    : Deep Learning & Image Processing

Description     : LAB_CNN_Object_Detection
"""

import cv2
import numpy as np
from ultralytics import YOLO

# set parking region
parking_boxes = [
    [(78,324),(179,325),(85,436),(-25,436)],
    [(180,325),(274,324),(199,436),(83,437)],
    [(273,325),(366,324),(311,435),(199,437)],
    [(366,325),(457,324),(420,433),(311,435)],
    [(457,324),(545,323),(527,434),(418,434)],
    [(546,322),(635,322),(634,432),(526,433)],
    [(636,322),(725,322),(745,432),(635,432)],
    [(726,321),(813,321),(852,430),(744,431)],
    [(814,321),(902,320),(957,431),(851,431)],
    [(902,322),(990,320),(1067,430),(957,430)],
    [(992,320),(1080,322),(1173,430),(1065,430)],
    [(1081,320),(1170,320),(1277,428),(1173,430)],
    [(1171,320),(1251,320),(1380,428),(1276,427)]
]

# initialize
parking_state = [0] * len(parking_boxes)
frame_count = 0
model = YOLO("yolo11l.pt")
cap = cv2.VideoCapture("DLIP_parking_test_video.avi")
file = open("counting_result.txt", "w")

while True:
    # get frame from video
    ret, source_img = cap.read()
    if not ret:
        break

    # get objects info from yolo11l
    objects = model(source_img, verbose=False)

    # initialize
    parking_state = [0] * len(parking_boxes)
    parked_car_count = 0
    label_idx = 0
    
    # check parking region
    for parking_box in parking_boxes:
        parking_point = np.array(parking_box, np.int32)
        cv2.polylines(source_img, [parking_point], True, (0, 255, 0), 2)
        car_flag = 0

        # check detected objects
        for object in objects:
            for box in object.boxes:
                # check if object is a car
                object_type = int(box.cls[0])
                if object_type != 2:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                center_x = (x1 + x2)/2
                center_y = (y1 + y2)/2

                # check parking region if there is a car
                check_inside = cv2.pointPolygonTest(parking_point, (center_x, center_y), False)
                if check_inside >= 0:
                    cv2.polylines(source_img, [parking_point], True, (0, 0, 255), 2)
                    cv2.rectangle(source_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    parked_car_count += 1
                    car_flag = 1
        # make parking number signs
        label_idx += 1
        label = str(label_idx)
        x, y = parking_box[0]
        (text_width, _), _ = cv2.getTextSize(label, 0, 1, 2)
        cv2.rectangle(source_img, (x - text_width//2 + 40, y - 40), (x + text_width//2 + 50, y - 5), (255, 255, 255), -1)
        if car_flag == 1:
            cv2.putText(source_img, label, (x - text_width//2 + 45, y - 10), 0, 1, (0, 0, 255), 2)
        else:
            cv2.putText(source_img, label, (x - text_width//2 + 45, y - 10), 0, 1, (0, 255, 0), 2)
    
    available_parking_space = 13 - parked_car_count

    # put info on image
    cv2.rectangle(source_img, (15, 10), (500, 55), (255, 255, 255), -1)
    cv2.rectangle(source_img, (15, 50), (500, 95), (255, 255, 255), -1)
    cv2.putText(source_img, f"Vehicles: {parked_car_count}", (20, 40), 0, 1, (255, 0, 0), 2)
    cv2.putText(source_img, f"Available: {available_parking_space}", (20, 80), 0, 1, (0, 255, 0), 2)

    # write info
    file.write(f"{frame_count},{parked_car_count}\n")          

    cv2.imshow("Video",source_img)
    if cv2.waitKey(1)==27:
        break

    # frame count
    frame_count += 1

# close all
file.close()
cap.release()
cv2.destroyAllWindows()