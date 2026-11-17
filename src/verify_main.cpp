#include <iostream>
#include <Eigen/Dense>

int main() {
    Eigen::Matrix3d m = Eigen::Matrix3d::Identity();
    std::cout << "Eigen3 works! Identity determinant: " << m.determinant() << std::endl;
    return 0;
}
