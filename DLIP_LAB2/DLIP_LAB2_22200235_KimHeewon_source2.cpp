/******************************************************************************/
/*                 LAB: Color Image Segmentation Magic Cloak 2                */
/*                   School of Mechanical & Control Engineering               */
/*                            Handong Global University                       */
/******************************************************************************/
/* class : DLIP (Deep Learning Image Processing)                              */
/* prof  : Young-Keun Kim                                                     */
/* author: Hee-Won Kim                                                        */
/* date  : 2026-04-20                                                         */
/******************************************************************************/

#include "opencv2/video/tracking.hpp"
#include "opencv2/imgproc/imgproc.hpp"
#include <iostream>
#include <opencv2/opencv.hpp>

using namespace cv;
using namespace std;

// global variables
Mat first_img;
bool video_start = true;
vector<vector<Point>> contours;
int hmin = 35, hmax = 80, smin = 50, smax = 255, vmin = 28, vmax = 255;
VideoCapture cap("LAB_MagicCloak_Sample2.mp4");

// check if video is open
int init_video();
// Update the video frame
int set_new_video_frame(Mat& src, Mat& dst);
// set dst as the output of InRange
Mat in_range_mat(Mat src);
// get contours of in ranged image
void get_contours(Mat src);
// Find the Contour with the largest area and return max_idx
int largest_contour_area();
//  Draw the max Contour on Black-background  Image
Mat draw_max_contour_area(int idx);
// make a magic cloak image
void make_magic_cloak(Mat src, Mat dst);
// if there are contours, process them
void contour_process(Mat dst);
// close video
void close_video();

int main()
{
	Mat image, result;
	Mat in_ranged_mat;

	// check if video is open. if not, return -1
	if (!init_video()) return -1;

	while (true)
	{
		// Update the video frame. if there is no image, break
		if (!set_new_video_frame(image, result)) break;

		// set image as the output of InRange
		in_ranged_mat = in_range_mat(image);

		// get contours of in ranged image
		get_contours(in_ranged_mat);

		// if there are contours, process them
		contour_process(result);

		// show src and dst image
		imshow("Source", image);
		imshow("Result",  result);

		// video off
		char c = (char)waitKey(10);
		if (c == 27)
			break;
	}

	// close video
	close_video();

	return 0;
}

// check if video is open
int init_video() {
	if (!cap.isOpened())	// if not success, exit the programm
	{
		cout << "Cannot open the video cam\n";
		return 0;
	}
	return 1;
}

// Update the video frame
int set_new_video_frame(Mat& src, Mat& dst) {
	//  read a new frame from video
	bool bSuccess = cap.read(src);
	if (!bSuccess)	// if not success, break loop
	{
		cout << "Cannot find a frame from  video stream\n";
		return 0;
	}

	// resize src frame
	resize(src, src, cv::Size(src.cols/4, src.rows/4));
	// update dst frame
	src.copyTo(dst);

	// save fisrt frame
	if (video_start) {
		video_start = false;
		src.copyTo(first_img);
	}

	return 1;
}

// set dst as the output of InRange
Mat in_range_mat(Mat src) {
	Mat hsv, dst;

	// Convert BGR to HSV
	cvtColor(src, hsv, COLOR_BGR2HSV);

	// set dst as the output of InRange
	inRange(hsv, Scalar(MIN(hmin, hmax), MIN(smin, smax), MIN(vmin, vmax)),
	Scalar(MAX(hmin, hmax), MAX(smin, smax), MAX(vmin, vmax)), dst);

	return dst;
}

// get contours of in ranged image
void get_contours(Mat src) {
	// Post-Processing: morphology
	Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
	morphologyEx(src, src, MORPH_OPEN, kernel);

	// Find All Contour
	findContours(src, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
}

// Find the Contour with the largest area and return max_idx
int largest_contour_area() {
	double maxArea = 200;
	int idx = 0;
	for (int i = 0; i < contours.size(); i++)
		if (contourArea(contours[i]) > maxArea) {
			maxArea = contourArea(contours[i]);
			idx = i;
		}

	return idx;
}

//  Draw the max Contour on Black-background  Image
Mat draw_max_contour_area(int idx) {
	// Draw max Contour
	Mat dst = Mat::zeros(first_img.size(), CV_8UC3);
	drawContours(dst, contours, idx, Scalar(255, 255, 255), -1, 8);

	// Post-Processing: morphology
	Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
	morphologyEx(dst, dst, MORPH_DILATE, kernel);

	return dst;
}

// make a magic cloak image
void make_magic_cloak(Mat src, Mat dst) {
	Mat src_not, front_img, back_img;

	bitwise_not(src, src_not);
	back_img = first_img & src;
	front_img = dst & src_not;
	dst = back_img + front_img;
}

// if there are contours, process them
void contour_process(Mat dst) {
	// check if there is contour
	if (contours.size() > 0)
	{
		// Find the Contour with the largest area
		int maxArea_idx = largest_contour_area();

		//  Draw the max Contour on Black-background  Image
		Mat contour_area_image = draw_max_contour_area(maxArea_idx);

		// make a magic cloak image
		make_magic_cloak(contour_area_image, dst);
	}
}

// close video
void close_video() {
	cap.release();
	destroyAllWindows();
}