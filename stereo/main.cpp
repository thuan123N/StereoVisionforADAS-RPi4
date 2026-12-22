/**
@file main.cpp
@brief Runs the stereo pipeline and saves or streams the results.

Ported to OpenCV 4 and headless use. Two modes:

  ./stereovisionforadas [data_dir=./data] [out_dir=./out]
      Image sequence (KITTI layout: data_dir/left/%010d.png, data_dir/right/%010d.png).
      Each frame's objects, stixels and disparity are stacked into out_dir/%010d.jpg,
      and out_dir/index.html lists them.

  ./stereovisionforadas --live <left_url> <right_url>
      Simulation with two live MJPEG streams (any URL or device OpenCV can open).
      Each frame is cropped to the KITTI geometry, processed, and written to stdout as a
      JPEG, one after another (an MJPEG stream). Logs go to stderr.
      The cameras are not a calibrated stereo pair, so distances are only illustrative.

Build with -DSHOW_WINDOWS to get the original windows back in sequence mode.
Original: tkwoo (wtk1101@gmail.com), 2017.
*/

#include <opencv2/opencv.hpp>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>

#include "StereoVisionForADAS.h"
#include "SurfaceNormal.h"

using namespace std;
using namespace cv;

static void label(Mat& img, const string& text)
{
	rectangle(img, Rect(0, 0, img.cols, 22), Scalar(0, 0, 0), FILLED);
	putText(img, text, Point(6, 16), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 1, LINE_AA);
}

struct Pipeline {
	StereoCamParam_t param = CStereoVisionForADAS::InitStereoParam(KITTI);
	CStereoVisionForADAS stereo{param};
	CSuNoVeMap snv{param};

	// Runs the algorithm on one pair; returns the processing time in ms.
	double Process(Mat& imgLeft, Mat& imgRight, Mat& imgDisp8)
	{
		int64 t = getTickCount();
		stereo.Objectness(imgLeft, imgRight);
		stereo.m_matDisp16.convertTo(imgDisp8, CV_8U, 255 / (param.m_nNumberOfDisp * 16.));
		snv.Compute(imgDisp8);
		return (getTickCount() - t) * 1000. / getTickFrequency();
	}

	// Disparity in colour, with surface normals (green) and rejected points (red).
	Mat DisparityView(const Mat& imgDisp8)
	{
		Mat img;
		applyColorMap(imgDisp8, img, COLORMAP_JET);
		const double f = param.objCamParam.m_dFocalLength;
		const Size src = param.objCamParam.m_sizeSrc;
		for (size_t i = 0; i < snv.m_objValidSNVs.size(); i++) {
			Point3d ptDir = 0.15 * snv.m_objValidSNVs[i].m_vec3dDirection / snv.m_objValidSNVs[i].dScale;
			Point3d pt = ptDir + snv.m_objValidSNVs[i].m_ptPositionRealWorld;
			line(img, snv.m_objValidSNVs[i].m_ptPositionImage,
			     Point(pt.x * f / pt.z + src.width / 2, pt.y * f / pt.z + src.height / 2), Scalar(0, 255, 0));
		}
		for (size_t i = 0; i < snv.m_objTrashSNVs.size(); i++)
			line(img, snv.m_objTrashSNVs[i].m_ptPositionImage, snv.m_objTrashSNVs[i].m_ptPositionImage, Scalar(0, 0, 255));
		return img;
	}
};

static int RunSequence(const string& dataDir, const string& outDir)
{
	mkdir(outDir.c_str(), 0755);
	Pipeline p;
	char chLeft[512], chRight[512], chOut[512];
	double dTotalMs = 0.;
	int cntFrame = 0;

	for (;; cntFrame++) {
		snprintf(chLeft, sizeof chLeft, "%s/left/%010d.png", dataDir.c_str(), cntFrame);
		snprintf(chRight, sizeof chRight, "%s/right/%010d.png", dataDir.c_str(), cntFrame);
		Mat imgLeft = imread(chLeft, IMREAD_COLOR);
		Mat imgRight = imread(chRight, IMREAD_COLOR);
		if (imgLeft.empty() || imgRight.empty()) break;

		Mat imgDisp8;
		double dMs = p.Process(imgLeft, imgRight, imgDisp8);
		dTotalMs += dMs;
		printf("frame %d: %.1f ms, %zu objects\n", cntFrame, dMs, p.stereo.m_vecobjBB.size());

		Mat imgDispColor = p.DisparityView(imgDisp8);
		Mat imgResult = imgLeft.clone();
		Mat imgStixel = imgLeft.clone();
		p.stereo.Display(imgResult, imgStixel);

#ifdef SHOW_WINDOWS
		imshow("vec", imgDispColor);
		imshow("result", imgResult);
		imshow("stixel", imgStixel);
		if (waitKey(0) == 27) break;
#endif
		Size sz = imgLeft.size();
		resize(imgResult, imgResult, sz);
		resize(imgStixel, imgStixel, sz);
		resize(imgDispColor, imgDispColor, sz);
		label(imgResult, format("Frame %d  |  Objects (distance)  |  %.0f ms", cntFrame, dMs));
		label(imgStixel, "Stixels");
		label(imgDispColor, "Disparity (red = near) + surface normals");
		Mat imgPanel;
		vconcat(vector<Mat>{imgResult, imgStixel, imgDispColor}, imgPanel);
		snprintf(chOut, sizeof chOut, "%s/%010d.jpg", outDir.c_str(), cntFrame);
		imwrite(chOut, imgPanel, {IMWRITE_JPEG_QUALITY, 85});
	}

	if (cntFrame == 0) {
		cerr << "No images found in " << dataDir << "/left and " << dataDir << "/right" << endl;
		return 1;
	}

	ofstream html(outDir + "/index.html");
	html << "<!doctype html><meta charset=utf-8><title>Stereo Vision for ADAS</title>"
	        "<style>body{margin:0;background:#111;color:#ddd;font:15px system-ui}h1{font-size:18px;margin:14px}"
	        "p{margin:0 14px 12px;color:#999}img{display:block;max-width:100%;margin:0 auto 18px}</style>"
	        "<h1>Stereo Vision for ADAS · Raspberry Pi 4</h1>"
	     << "<p>" << cntFrame << " frames (KITTI), average " << format("%.0f", dTotalMs / cntFrame)
	     << " ms/frame. Each image: objects with distance, stixels, disparity map.</p>";
	for (int i = 0; i < cntFrame; i++) html << format("<img loading=lazy src=\"%010d.jpg\" alt=\"frame %d\">", i, i);
	html.close();

	printf("done: %d frames, average %.1f ms/frame, results in %s\n", cntFrame, dTotalMs / cntFrame, outDir.c_str());
	return 0;
}

// Keeps only the newest frame of a stream, so processing never falls behind the cameras.
struct LatestFrame {
	VideoCapture cap;
	mutex m;
	Mat frame;
	int64 seq = 0;
	atomic<bool> alive{true};
	thread th;

	bool Open(const string& src)
	{
		if (!cap.open(src, CAP_FFMPEG) && !cap.open(src)) return false;
		th = thread([this] {
			Mat f;
			while (cap.read(f)) {
				lock_guard<mutex> g(m);
				f.copyTo(frame);
				seq++;
			}
			alive = false;
		});
		return true;
	}
	int64 Get(Mat& out)
	{
		lock_guard<mutex> g(m);
		frame.copyTo(out);
		return seq;
	}
};

// Same-size, KITTI-shaped band from the middle of a camera frame.
static Mat CropToKitti(const Mat& src, Size target)
{
	double scale = (double)target.width / src.cols;
	Mat resized;
	resize(src, resized, Size(target.width, max(target.height, (int)lround(src.rows * scale))));
	return resized(Rect(0, (resized.rows - target.height) / 2, target.width, target.height)).clone();
}

static int RunLive(const string& leftSrc, const string& rightSrc)
{
	Pipeline p;
	const Size size = p.param.objCamParam.m_sizeSrc;
	LatestFrame left, right;
	if (!left.Open(leftSrc) || !right.Open(rightSrc)) {
		cerr << "error: cannot open " << leftSrc << " or " << rightSrc << endl;
		return 1;
	}
	int64 lastL = 0, lastR = 0, frames = 0;
	double avgMs = 0.;
	vector<uchar> jpg;
	while (left.alive && right.alive) {
		Mat rawL, rawR;
		int64 sL = left.Get(rawL), sR = right.Get(rawR);
		if (rawL.empty() || rawR.empty() || (sL == lastL && sR == lastR)) {
			this_thread::sleep_for(chrono::milliseconds(5));
			continue;
		}
		lastL = sL;
		lastR = sR;

		Mat imgLeft = CropToKitti(rawL, size), imgRight = CropToKitti(rawR, size);
		Mat imgDisp8;
		double dMs = p.Process(imgLeft, imgRight, imgDisp8);
		avgMs = frames++ ? 0.9 * avgMs + 0.1 * dMs : dMs;

		Mat imgResult = imgLeft.clone(), imgStixel = imgLeft.clone();
		p.stereo.Display(imgResult, imgStixel);
		Mat imgDispColor = p.DisparityView(imgDisp8);
		resize(imgResult, imgResult, size);
		resize(imgDispColor, imgDispColor, size);
		label(imgResult, format("SIMULATION (uncalibrated cameras)  |  %zu objects  |  %.0f ms/frame",
		                        p.stereo.m_vecobjBB.size(), avgMs));
		label(imgDispColor, "Disparity (red = near) + surface normals");
		Mat imgPanel;
		vconcat(imgResult, imgDispColor, imgPanel);

		imencode(".jpg", imgPanel, jpg, {IMWRITE_JPEG_QUALITY, 80});
		if (fwrite(jpg.data(), 1, jpg.size(), stdout) != jpg.size() || fflush(stdout) != 0) break;
		if (frames % 50 == 1) fprintf(stderr, "live: %lld frames, %.0f ms/frame\n", (long long)frames, avgMs);
	}
	fprintf(stderr, "error: a camera stream ended\n");
	left.cap.release();
	right.cap.release();
	_exit(0);  // reader threads may still be blocked in read()
}

int main(int argc, char** argv)
{
	if (argc >= 2 && string(argv[1]) == "--live") {
		if (argc < 4) {
			cerr << "usage: " << argv[0] << " --live <left_url> <right_url>" << endl;
			return 2;
		}
		return RunLive(argv[2], argv[3]);
	}
	return RunSequence(argc > 1 ? argv[1] : "./data", argc > 2 ? argv[2] : "./out");
}
