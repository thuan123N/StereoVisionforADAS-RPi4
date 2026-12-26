/**
@file main.cpp
@brief Runs the stereo pipeline and saves or streams the results.

Ported to OpenCV 4 and headless use. Two modes:

  ./stereovisionforadas [data_dir=./data] [out_dir=./out]
      Image sequence (KITTI layout: data_dir/left/%010d.png, data_dir/right/%010d.png).
      Each frame's objects, stixels and disparity are stacked into out_dir/%010d.jpg,
      and out_dir/index.html lists them.

  ./stereovisionforadas --live <left_url> <right_url> [--calib stereo.yml]
      Two live MJPEG streams (any URL or device OpenCV can open). Results are written to
      stdout as JPEGs, one after another (an MJPEG stream). Logs go to stderr.
      Without --calib: each frame is cropped to the KITTI geometry and the KITTI camera
      parameters are used, so distances are only illustrative.
      With --calib (written by camserver/calib.py): frames are rectified with the
      calibration, processed at PROC_SCALE of its size, and the measured focal length and
      baseline are used.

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
	StereoCamParam_t param;
	CStereoVisionForADAS stereo;
	CSuNoVeMap snv;

	bool normals = true;   // surface normals cost time and clutter the live view

	explicit Pipeline(StereoCamParam_t p) : param(p), stereo(param), snv(param) {}

	// Runs the algorithm on one pair; returns the processing time in ms.
	double Process(Mat& imgLeft, Mat& imgRight, Mat& imgDisp8)
	{
		int64 t = getTickCount();
		stereo.Objectness(imgLeft, imgRight);
		stereo.m_matDisp16.convertTo(imgDisp8, CV_8U, 255 / (param.m_nNumberOfDisp * 16.));
		if (normals) snv.Compute(imgDisp8);
		return (getTickCount() - t) * 1000. / getTickFrequency();
	}

	// Disparity in colour, with surface normals (green) and rejected points (red).
	Mat DisparityView(const Mat& imgDisp8)
	{
		Mat img;
		applyColorMap(imgDisp8, img, COLORMAP_JET);
		if (!normals) return img;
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
	Pipeline p(CStereoVisionForADAS::InitStereoParam(KITTI));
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
		label(imgDispColor, "Disparity (red = near)");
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

// Rectification maps plus the camera parameters measured by the chessboard calibration.
struct Calibration {
	Size calibSize;        // size the calibration was computed at
	Mat mapLx, mapLy, mapRx, mapRy;
	StereoCamParam_t param; // for the processing size
};

static const double PROC_SCALE = 0.75;  // process at 75% of the calibration size (960x540 for 1280x720)
static const double MIN_DIST_M = 0.4;   // nearest distance the disparity search covers

static bool LoadCalibration(const string& path, Calibration& c)
{
	FileStorage fs(path, FileStorage::READ);
	if (!fs.isOpened()) return false;
	Mat K1, D1, K2, D2, R1, R2, P1, P2, T;
	int w = 0, h = 0;
	fs["width"] >> w; fs["height"] >> h;
	fs["K1"] >> K1; fs["D1"] >> D1; fs["K2"] >> K2; fs["D2"] >> D2;
	fs["R1"] >> R1; fs["R2"] >> R2; fs["P1"] >> P1; fs["P2"] >> P2; fs["T"] >> T;
	if (w <= 0 || h <= 0 || P1.empty() || T.empty()) return false;

	c.calibSize = Size(w, h);
	initUndistortRectifyMap(K1, D1, R1, P1, c.calibSize, CV_16SC2, c.mapLx, c.mapLy);
	initUndistortRectifyMap(K2, D2, R2, P2, c.calibSize, CV_16SC2, c.mapRx, c.mapRy);

	StereoCamParam_t& p = c.param;
	CameraParam_t& cam = p.objCamParam;
	cam.m_sizeSrc = Size((int)lround(w * PROC_SCALE), (int)lround(h * PROC_SCALE));
	cam.m_dFocalLength = P1.at<double>(0, 0) * PROC_SCALE;
	cam.m_dOx = P1.at<double>(0, 2) * PROC_SCALE;
	cam.m_dOy = P1.at<double>(1, 2) * PROC_SCALE;
	cam.m_dPitchDeg = 0.;      // camera assumed level; the ground is still found from the data
	cam.m_dCameraHeight = 0.5;
	p.m_dBaseLine = norm(T);   // metres, because the square size was given in metres
	p.m_dMaxDist = 8.;         // indoor range
	p.m_nWindowSize = 9;
	// the wide near search finds false matches on plain or dark areas: keep only points
	// that match the same way from the right image, and only clear winners
	p.m_nDisp12MaxDiff = 1;
	p.m_nUniquenessRatio = 10;
	// disparity of the nearest point we want, rounded up to a multiple of 16 as StereoBM needs
	int nDisp = (int)ceil(cam.m_dFocalLength * p.m_dBaseLine / MIN_DIST_M / 16.) * 16;
	p.m_nNumberOfDisp = min(max(nDisp, 32), 160);
	CStereoVisionForADAS::PitchDegToVanishingLine(p);
	return true;
}

// Obstacles closer than maxDist, found from the disparity alone. The original algorithm
// first fits the road and then looks for things standing on it; indoors, with no floor in
// view, it finds nothing. This finds blobs of near disparity instead.
struct NearObstacle {
	Rect box;
	double dist;  // metres, median over the blob
	size_t pts;   // matched pixels behind it
};

// Share of a box's pixels that must hold a real match, per distance band. Mismatches on
// dark or plain areas scatter, and the nearest band, with the widest search, gets the most.
static const double NEAR_MIN_DENSITY[] = {0.12, 0.08, 0.06, 0.06};

static vector<NearObstacle> FindNearObstacles(const Mat& disp16, const StereoCamParam_t& p, double maxDist)
{
	const double fB = p.objCamParam.m_dFocalLength * p.m_dBaseLine;
	Mat disp;
	disp16.convertTo(disp, CV_32F, 1. / 16);
	Mat valid = disp >= fB / maxDist;
	morphologyEx(valid, valid, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(3, 3)));
	const int minArea = disp.rows * disp.cols / 200;
	const Mat closeKernel = getStructuringElement(MORPH_ELLIPSE, Size(21, 21));
	vector<NearObstacle> out;
	// One pass per distance band, so a hand-held object is not merged with the person behind it.
	// Bands overlap by 15% so an object on a boundary is still found whole in one of them.
	const double edges[] = {0., 0.6, 0.9, 1.3, maxDist};
	for (int b = 0; b + 1 < (int)(sizeof edges / sizeof edges[0]); b++) {
		double zNear = edges[b] * 0.85, zFar = edges[b + 1] * 1.15;
		Mat band = valid & (disp >= fB / zFar);
		if (zNear > 0) band &= disp < fB / zNear;
		// textureless surfaces only match at their edges: close the gaps between the edges
		Mat solid, labels, stats, centroids;
		morphologyEx(band, solid, MORPH_CLOSE, closeKernel);
		int n = connectedComponentsWithStats(solid, labels, stats, centroids, 8, CV_32S);
		for (int i = 1; i < n; i++) {
			if (stats.at<int>(i, CC_STAT_AREA) < minArea) continue;
			Rect box(stats.at<int>(i, CC_STAT_LEFT), stats.at<int>(i, CC_STAT_TOP),
			         stats.at<int>(i, CC_STAT_WIDTH), stats.at<int>(i, CC_STAT_HEIGHT));
			vector<float> d;
			for (int y = box.y; y < box.y + box.height; y++)
				for (int x = box.x; x < box.x + box.width; x++)
					if (labels.at<int>(y, x) == i && band.at<uchar>(y, x)) d.push_back(disp.at<float>(y, x));
			if (d.size() < 300) continue;  // mostly filled-in gap, too little real data
			double density = (double)d.size() / box.area();
			nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
			NearObstacle o{box, fB / d[d.size() / 2], d.size()};
			if (getenv("NEAR_DEBUG"))
				fprintf(stderr, "band %d box %dx%d at %d,%d  pts %zu  density %.3f  dist %.2f\n", b, box.width, box.height,
				        box.x, box.y, d.size(), density, o.dist);
			if (density < NEAR_MIN_DENSITY[b]) continue;  // scattered mismatches, not a surface
			out.push_back(o);
		}
	}
	// A sparse disparity map breaks one object into pieces, and an object on a band boundary
	// is found in both bands. Merge boxes that touch (within GAP px) and lie at about the same
	// distance; a hand-held object well in front of a person stays separate.
	const int GAP = disp.cols / 40;
	for (bool merged = true; merged;) {
		merged = false;
		for (size_t i = 0; i < out.size() && !merged; i++)
			for (size_t j = i + 1; j < out.size() && !merged; j++) {
				NearObstacle &a = out[i], &b = out[j];
				Rect grown(a.box.x - GAP, a.box.y - GAP, a.box.width + 2 * GAP, a.box.height + 2 * GAP);
				if ((grown & b.box).area() == 0 || fabs(a.dist - b.dist) > 0.2 * min(a.dist, b.dist)) continue;
				a.dist = (a.dist * a.pts + b.dist * b.pts) / (a.pts + b.pts);
				a.pts += b.pts;
				a.box |= b.box;
				out.erase(out.begin() + j);
				merged = true;
			}
	}
	// far first, so near boxes are drawn on top
	sort(out.begin(), out.end(), [](const NearObstacle& a, const NearObstacle& b) { return a.dist > b.dist; });
	return out;
}

static void DrawNearObstacles(Mat& img, const vector<NearObstacle>& obs)
{
	for (const NearObstacle& o : obs) {
		Scalar c = o.dist < 0.8 ? Scalar(0, 0, 255) : o.dist < 1.5 ? Scalar(0, 140, 255) : Scalar(0, 220, 255);
		rectangle(img, o.box, c, 2);
		string t = format("%.2f m", o.dist);
		int base = 0;
		Size ts = getTextSize(t, FONT_HERSHEY_SIMPLEX, 0.7, 2, &base);
		Point org(o.box.x + 4, max(o.box.y, ts.height + 26) - 6);
		rectangle(img, Rect(org.x - 3, org.y - ts.height - 4, ts.width + 6, ts.height + 9), c, FILLED);
		putText(img, t, org, FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 0), 2, LINE_AA);
	}
}

static const double NEAR_DIST_M = 2.0;  // live view boxes anything closer than this

static int RunLive(const string& leftSrc, const string& rightSrc, const string& calibPath)
{
	Calibration calib;
	const bool calibrated = !calibPath.empty() && LoadCalibration(calibPath, calib);
	if (!calibPath.empty() && !calibrated) fprintf(stderr, "error: cannot read calibration %s, using KITTI parameters\n", calibPath.c_str());
	if (calibrated)
		fprintf(stderr, "calibration: f=%.0f px, B=%.1f cm, %d disparities, %dx%d\n", calib.param.objCamParam.m_dFocalLength,
		        calib.param.m_dBaseLine * 100, calib.param.m_nNumberOfDisp, calib.param.objCamParam.m_sizeSrc.width,
		        calib.param.objCamParam.m_sizeSrc.height);

	Pipeline p(calibrated ? calib.param : CStereoVisionForADAS::InitStereoParam(KITTI));
	p.normals = false;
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

		Mat imgLeft, imgRight;
		if (calibrated) {
			// both cameras to the calibration size, rectify so matching points share a row, then scale down
			Mat l, r;
			resize(rawL, l, calib.calibSize, 0, 0, INTER_AREA);
			resize(rawR, r, calib.calibSize, 0, 0, INTER_AREA);
			remap(l, l, calib.mapLx, calib.mapLy, INTER_LINEAR);
			remap(r, r, calib.mapRx, calib.mapRy, INTER_LINEAR);
			resize(l, imgLeft, size, 0, 0, INTER_AREA);
			resize(r, imgRight, size, 0, 0, INTER_AREA);
		} else {
			imgLeft = CropToKitti(rawL, size);
			imgRight = CropToKitti(rawR, size);
		}
		Mat imgDisp8;
		double dMs = p.Process(imgLeft, imgRight, imgDisp8);
		avgMs = frames++ ? 0.9 * avgMs + 0.1 * dMs : dMs;

		Mat imgResult = imgLeft.clone(), imgStixel = imgLeft.clone();
		p.stereo.Display(imgResult, imgStixel);
		vector<NearObstacle> near;
		if (calibrated) {
			near = FindNearObstacles(p.stereo.m_matDisp16, p.param, NEAR_DIST_M);
			DrawNearObstacles(imgResult, near);
		}
		Mat imgDispColor = p.DisparityView(imgDisp8);
		resize(imgResult, imgResult, size);
		resize(imgDispColor, imgDispColor, size);
		if (calibrated)
			label(imgResult, format("CALIBRATED  B=%.1f cm  |  %zu road objects  |  %zu near (<%.0f m)  |  %.0f ms/frame",
			                        p.param.m_dBaseLine * 100, p.stereo.m_vecobjBB.size(), near.size(), NEAR_DIST_M, avgMs));
		else
			label(imgResult, format("SIMULATION (uncalibrated cameras)  |  %zu objects  |  %.0f ms/frame",
			                        p.stereo.m_vecobjBB.size(), avgMs));
		label(imgDispColor, "Disparity (red = near)");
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
		string calibPath;
		if (argc == 6 && string(argv[4]) == "--calib") calibPath = argv[5];
		if (argc != 4 && calibPath.empty()) {
			cerr << "usage: " << argv[0] << " --live <left_url> <right_url> [--calib stereo.yml]" << endl;
			return 2;
		}
		return RunLive(argv[2], argv[3], calibPath);
	}
	return RunSequence(argc > 1 ? argv[1] : "./data", argc > 2 ? argv[2] : "./out");
}
