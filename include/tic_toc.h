/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once

#include <ctime>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <algorithm>


using namespace std;

class TicToc
{
public:
    TicToc(std::string head = "", int screen = 0);

    void tic();
    double toc();
    double toc_with_others();
    void print_curr();
    void print_mean_max();
    
    double getCur();
    double getAvg();
    double getMax();
    double getMid();
    
private:
    std::chrono::time_point<std::chrono::system_clock> start, end;
    double avgTime, maxTime, medianTime, sumTime, currTime;
    uint64_t cnt;
    int screen_;
    std::vector<double> all_time_vec;
    std::string head_;

};

extern TicToc frontend_process_time;
extern TicToc feature_tracking_time;
extern TicToc optical_flow_time;
extern TicToc reverse_flow_time;

extern TicToc feature_extracting_time;
extern TicToc reject_with_F_time;
extern TicToc fast_corner_detection_time;
extern TicToc sorted_time;
extern TicToc key_points_selection_time;


extern TicToc process_imu_wheel_time;
extern TicToc process_imu_time;
extern TicToc preintegration_imu_time;
extern TicToc process_wheel_time;

extern TicToc initialization_time;

extern TicToc estimate_extrinsic_time;

extern TicToc triangulate_before_optimization;
extern TicToc backend_time;
extern TicToc ceres_solver_time;
extern TicToc display_depth_time;

extern TicToc marginalization_old;
extern TicToc marginalization_second_new;

extern TicToc imu_bias_estimation_time;


//detailed
extern TicToc sfm_time;
extern TicToc PnP_time;
