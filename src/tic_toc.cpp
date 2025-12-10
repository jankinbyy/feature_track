#include "../include/tic_toc.h"
std::string VINS_TIME_PATH;

TicToc::TicToc(std::string head, int screen)
{
    tic();
    head_ = head;
    screen_ = screen;
    avgTime = 0.0;
    sumTime = 0.0;
    maxTime = 0.0;
    medianTime = 0.0;
    cnt = 0;
}

void TicToc::tic()
{
    start = std::chrono::system_clock::now();
}

double TicToc::toc()
{
    end = std::chrono::system_clock::now();
    std::chrono::duration<double> elapsed_seconds = end - start;
    return elapsed_seconds.count() * 1000;
}

double TicToc::toc_with_others()
{
    end = std::chrono::system_clock::now();
    std::chrono::duration<double> elapsed_seconds = end - start;
    currTime = elapsed_seconds.count() * 1000;
    all_time_vec.push_back(currTime);
    cnt++;
    sumTime = sumTime + currTime;
    avgTime = sumTime / cnt;
    if(maxTime < currTime)
        maxTime = currTime;
    if(screen_ == 1) print_curr();
    return currTime;
}

void TicToc::print_curr(){
    std::cout << head_ << " current time: " << std::fixed << std::setprecision(4) << currTime << " ms" << std::endl;
}

void TicToc::print_mean_max(){
    if (screen_ == 2){

        std::ofstream f;
        f.open(VINS_TIME_PATH + head_ + ".txt");
        f << std::fixed;

        int time_vec_size = all_time_vec.size();
        // f << "# num  time" << std::endl;
        // for (int i=0;i < time_vec_size;i++)
        // {
        //     f << i << " " << std::setprecision(4) << all_time_vec[i] << std::endl;
        // }

        std::sort(all_time_vec.begin(), all_time_vec.end());
        if(cnt > 0) medianTime = all_time_vec[(cnt/2)];

        f << head_ << " mean time: " << std::fixed << std::setprecision(4) << avgTime << " ms"
                 << " median time: " << std::fixed << std::setprecision(4) << medianTime << " ms"
                 << " max time: " << std::fixed << std::setprecision(4) << maxTime << " ms" << std::endl;

        f.close();
    }

    std::cout << head_ << " mean time: " << std::fixed << std::setprecision(4) << avgTime << " ms"
              << " median time: " << std::fixed << std::setprecision(4) << medianTime << " ms"
              << " max time: " << std::fixed << std::setprecision(4) << maxTime << " ms" << std::endl;
}

double TicToc::getCur(){
    return currTime;
}

double TicToc::getAvg() {
    return avgTime;
}

double TicToc::getMax(){
    return maxTime;
}

double TicToc::getMid(){
    return medianTime;
}