/******************************************************************************/
/*                    LAB: Grayscale Image Segmentation - Gear                */
/*                   School of Mechanical & Control Engineering               */
/*                            Handong Global University                       */
/******************************************************************************/
/* class : DLIP (Deep Learning Image Processing)                              */
/* prof  : Young-Keun Kim                                                     */
/* author: Hee-Won Kim                                                        */
/* date  : 2026-04-03                                                         */
/******************************************************************************/

#include <iostream>
#include <opencv.hpp>

using namespace cv;
using namespace std;

// Find gear center point
Point2d find_gear_center(vector<vector<Point>> contours);

// Find root circle radius
float find_root_circle_radius(vector<vector<Point>> contours, Point2d center, float radius);

// contour area average calculation
float contour_area_avg(vector<vector<Point>> contours);

// standard deviation calculation
double standard_deviation(vector<vector<Point>> contours, float average);

// Set defect flag: If is there defect, turn on the flag. If not, turn off the flag
int defect_flag(float area, float average, double std_dev);

int main() {
    // source image open
    string img_path[4] = {"Gear1.jpg", "Gear2.jpg", "Gear3.jpg", "Gear4.jpg"};

    // Check all gears
    for (int img_idx = 0; img_idx < 4; img_idx++) {
        // read image
        Mat src_img = imread(img_path[img_idx], IMREAD_GRAYSCALE);
        if (src_img.empty()) {
            cerr << "Can't open image" << endl;

            return -1;
        }

        // set variable
        Mat thres_img, morph_img, result_img;
        Mat kernel = Mat::ones(3, 3, CV_8UC1);
        vector<vector<Point>> contours_1st, contours_2nd;
        float min_radius = src_img.rows * src_img.cols;
        float contour_avg = 0;
        Scalar contour_color;
        Scalar red_scalar = Scalar(0, 0, 255), blue_scalar = Scalar(255, 0, 0), green_scalar = Scalar(0, 255, 0);
        double std_dev;
        Rect teeth_bounding_rect;
        float contour_area = 0.0;
        int pass = 0, fail = 0;
        Mat drawing_img(src_img.size(), CV_32FC3,Scalar(0, 0, 0));
        Mat text_img(src_img.size(), CV_32FC3,Scalar(0, 0, 0));
        //

        // convert image gray scale to BGR scale
        cvtColor(src_img, result_img, COLOR_GRAY2BGR);

        // threshold(src_img, thres_img, 125, 255, THRESH_BINARY);
        morphologyEx(src_img, morph_img, MORPH_OPEN, kernel);

        // Find raw image contours
        findContours( morph_img, contours_1st, RETR_CCOMP, CHAIN_APPROX_NONE, Point(0, 0) );

        // Find gear center point
        Point2d gear_center = find_gear_center(contours_1st);

        // Find root circle radius
        min_radius = find_root_circle_radius(contours_1st, gear_center, min_radius);

        // Remove root circle part
        circle(morph_img, gear_center, min_radius + 2, 0, -1);
        kernel = Mat::ones(7, 7, CV_8UC1);
        morphologyEx(morph_img, morph_img, MORPH_OPEN, kernel);

        // Find contours
        findContours( morph_img, contours_2nd, RETR_CCOMP, CHAIN_APPROX_NONE, Point(0, 0) );

        // contour area average calculation
        contour_avg = contour_area_avg(contours_2nd);

        // standard deviation calculation
        std_dev = standard_deviation(contours_2nd, contour_avg);

        // Draw all contours
        int circle_flag = 0;
        for (int i = 0; i< contours_2nd.size(); i++) {
            // get contour area of each tooth
            contour_area = contourArea(contours_2nd[i]);

            // Set defect flag: If is there defect, turn on the flag. If not, turn off the flag
            circle_flag = defect_flag(contour_area, contour_avg, std_dev);

            // find each tooth's bounding rect
            teeth_bounding_rect = boundingRect(contours_2nd[i]);
            Point circle_point(teeth_bounding_rect.x + teeth_bounding_rect.width/2, teeth_bounding_rect.y + teeth_bounding_rect.height/2);

            // set the color of contouring tooth: detected tooth-red, normal tooth-green
            // in detect tooth case, draw circle
            // count normal teeth and defect teeth
            if (circle_flag) {
                contour_color = red_scalar;
                circle(result_img, circle_point, sqrt(contour_avg), blue_scalar, 2);
                fail ++;
            }
            else {
                contour_color = green_scalar;
                pass ++;
            }

            // draw teeth contours on the image
            drawContours( drawing_img, contours_2nd, i, contour_color, 1);
            drawContours( text_img, contours_2nd, i, contour_color, 1);

            // put each tooth contour area on the image
            Point textPos(teeth_bounding_rect.x, teeth_bounding_rect.y + teeth_bounding_rect.height/2);
            putText(text_img, to_string((int)contour_area), textPos, FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 1);
        }

        // print gear information
        cout << "Gear number: " << img_idx + 1 << endl;
        cout << "Teeth numbers: " << pass + fail << endl;
        cout << "Number of defective teeth: " << fail << endl;
        cout << "Diameter of the gear: " << min_radius * 2.0 << endl;
        cout << "AVG. teeth area: " << contour_avg << endl;

        // print result
        if (fail) cout << "Quality Inspection: Fail" << endl;
        else cout << "Quality Inspection: Pass" << endl;

        // show image
        imshow("Image " + to_string(img_idx + 1) + " result 1", src_img);
        imshow("Image " + to_string(img_idx + 1) + " result 2", text_img);
        imshow("Image " + to_string(img_idx + 1) + " result 3", drawing_img);
        imshow("Image " + to_string(img_idx + 1) + " result 4", result_img);
    }
    waitKey(0);

    return 0;
}

Point2d find_gear_center(vector<vector<Point>> contours) {
    double sum_x = 0.0, sum_y = 0.0;
    int count = 0;

    for (int i = 0; i < contours.size(); i++) {
        for (int j = 0; j < contours[i].size(); j++) {
            sum_x += contours[i][j].x;
            sum_y += contours[i][j].y;
            count++;
        }
    }
    Point2d center(sum_x / count, sum_y / count);

    return center;
}

float find_root_circle_radius(vector<vector<Point>> contours, Point2d center, float radius) {
    float x2 = 0.0, y2 = 0.0;
    int gear_outside = 0;

    for (int j = 0; j < contours[gear_outside].size(); j++) {
        x2 = (center.x - contours[gear_outside][j].x)*(center.x - contours[gear_outside][j].x);
        y2 = (center.y - contours[gear_outside][j].y)*(center.y - contours[gear_outside][j].y);
        if (sqrt(x2+y2) <= radius) radius = sqrt(x2+y2);
    }

    return radius;
}

float contour_area_avg(vector<vector<Point>> contours) {
    float average = 0.0;
    for (int i = 0; i < contours.size(); i++) average += contourArea(contours[i]);
    average/=contours.size();

    return average;
}

double standard_deviation(vector<vector<Point>> contours, float average) {
    // variance calculation
    double variance = 0.0;
    double area, std_dev;

    for (int i = 0; i < contours.size(); i++) {
        area = contourArea(contours[i]);
        variance += (area - average) * (area - average);
    }
    variance /= contours.size();
    // standard deviation calculation
    std_dev = sqrt(variance);

    return std_dev;
}

int defect_flag(float area, float average, double std_dev) {
    float gain = 1.0;
    int flag = 0;

    if ((area < average - std_dev * gain || area > average + std_dev * gain)
            && fabs(area - average) >= 200) {
        flag = 1;
            }
    else flag = 0;

    return flag;
}