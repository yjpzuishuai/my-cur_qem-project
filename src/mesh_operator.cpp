// #include <igl/readOBJ.h>
// #include <Eigen/Core>
// #include <iostream>

// int main(int argc, char *argv[])
// {
//     // 创建 Eigen 矩阵来存储顶点和面
//     Eigen::MatrixXd V;
//     Eigen::MatrixXi F;

//     // 从文件加载一个模型
//     // libigl/tutorial/shared/camelhead.off 是一个自带的示例模型
//     // 为了方便，你可以把它拷贝到你的项目根目录
//     // 或者使用绝对/相对路径
//     const char* model_path = "D:/VScode_pro/my_qem_project/data/bunny.obj";
//     if (!igl::readOBJ(model_path, V, F))
//     {
//         std::cerr << "Failed to load model: " << model_path << std::endl;
//         std::cerr << "Please make sure the path is correct." << std::endl;

//     }
    
//     std::cout << "Loaded model with " << V.rows() << " vertices and " << F.rows() << " faces." << std::endl;

//     // 在这里，你可以插入你的曲率计算和 QEM 简化算法
//     // ...
//     // ... my_qem_simplification(V, F, new_V, new_F);
//     // ...

//     // 创建一个 libigl 查看器
    
//     return 0;
// }


#include <igl/avg_edge_length.h>
#include <igl/parula.h>
#include <igl/per_corner_normals.h>
#include <igl/per_face_normals.h>
#include <igl/per_vertex_normals.h>
#include <igl/principal_curvature.h>
#include <igl/circulation.h>
#include <igl/collapse_least_cost_edge.h>
#include <igl/edge_flaps.h>
#include <igl/decimate.h>
#include <igl/shortest_edge_and_midpoint.h>
#include <igl/decimate_trivial_callbacks.h>
#include <igl/parallel_for.h>
#include <igl/read_triangle_mesh.h>
#include <igl/write_triangle_mesh.h>
#include <igl/remove_unreferenced.h>
#include <igl/cotmatrix.h>
#include <igl/massmatrix.h>
#include <igl/invert_diag.h>
#include <Eigen/Core>
#include <iostream>
#include <set>
#include <string>
#include<thread>
#include<chrono>
int main(int argc, char* argv[])
{
    using namespace std;
    using namespace Eigen;
    using namespace igl;


    if (argc < 4) {
        cerr << "Usage: " << argv[0] << " <input_mesh> <output_mesh> <target_faces>" << endl;
        cerr << "Example: " << argv[0] << " input.obj output.obj 1000" << endl;
        return 1;
    }

    string input_filename = argv[1];
    string output_filename = argv[2];
    int target_faces = stoi(argv[3]);

    cout << "Simplifying " << input_filename << " to " << target_faces << " faces..." << endl;

    // ��ȡԭʼ����
    MatrixXd OV, V;
    MatrixXi OF, F;
    if (!read_triangle_mesh(input_filename, OV, OF)) {
        cerr << "Failed to load mesh: " << input_filename << endl;
        return 1;
    }

    cout << "Original mesh: " << OV.rows() << " vertices, " << OF.rows() << " faces" << endl;

    // ���Ŀ���������ڵ��ڵ�ǰ������ֱ�ӱ��沢�˳�
    if (target_faces >= OF.rows()) {
        cout << "Target face count is greater than or equal to current face count. No simplification needed." << endl;
        if (!write_triangle_mesh(output_filename, OV, OF)) {
            cerr << "Failed to write mesh: " << output_filename << endl;
            return 1;
        }
        cout << "Mesh saved to: " << output_filename << endl;
        return 0;
    }
    // ׼������������ݽṹ
    F = OF;
    V = OV;

    VectorXi EMAP;
    MatrixXi E, EF, EI;
    igl::min_heap<std::tuple<double, int, int>> Q;
    Eigen::VectorXi EQ;
    MatrixXd C;
    int num_collapsed = 0;

    // ��ʼ�������ݽṹ
    edge_flaps(F, E, EMAP, EF, EI);
    C.resize(E.rows(), V.cols());
    EQ = Eigen::VectorXi::Zero(E.rows());

    double avg_edges_lenth = igl::avg_edge_length(V, F);
    cout << "ƽ���߳���" << avg_edges_lenth << endl;

    MatrixXd HN;
    SparseMatrix<double> L, M, Minv;
    igl::cotmatrix(V, F, L);
    igl::massmatrix(V, F, igl::MASSMATRIX_TYPE_VORONOI, M);
    igl::invert_diag(M, Minv);
    // Laplace-Beltrami of position
    HN = -Minv * (L * V);
    // Extract magnitude as mean curvature
    VectorXd H = HN.rowwise().norm();

    // Compute curvature directions via quadric fitting
    MatrixXd PD1, PD2;
    VectorXd PV1, PV2;
    auto start_time_compute_principal_curvature = std::chrono::high_resolution_clock::now();
    igl::principal_curvature(V, F, PD1, PD2, PV1, PV2);
    auto end_time_compute_principal_curvature = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_for_cur = end_time_compute_principal_curvature - start_time_compute_principal_curvature;
    cout << "  - compute_principal_curvature time: " << elapsed_for_cur.count() << " seconds" << endl;
    // mean curvature
    // std::cout << PV2 << std::endl;
    // std::cout << PD2 << std::endl;
    //��ʼ��Q����
    std::vector<Eigen::Matrix4d> q_matrices(V.rows(), Eigen::Matrix4d::Zero());
    Eigen::MatrixXd N;
    igl::per_face_normals(V, F, N);

    const int num_threads = std::thread::hardware_concurrency();

    // 1. �����ֲ߳̾��洢
    //    ÿ���̶߳�����һ�������� q_matrices ����
    std::vector<std::vector<Eigen::Matrix4d>> thread_local_q_matrices(
        num_threads,
        std::vector<Eigen::Matrix4d>(V.rows(), Eigen::Matrix4d::Zero())
    );

    igl::parallel_for1(F.rows(), [&](const int f_idx, const int thread_id) {
        Eigen::RowVector3d n = N.row(f_idx);
        Eigen::RowVector3d v0 = V.row(F(f_idx, 0));
        double d = -n.dot(v0);
        Eigen::Vector4d p;
        p << n.transpose(), d;

        // ���� Kp
        Eigen::Matrix4d Kp = p * p.transpose();

        // �� Kp �ۼӵ����̵߳ľֲ� q_matrices ��
        for (int j = 0; j < 3; ++j) {
            thread_local_q_matrices[thread_id][F(f_idx, j)] += Kp;
        }
        }, 10000);
    for (int i = 0; i < num_threads; ++i) {
        for (size_t j = 0; j < V.rows(); ++j) {
            q_matrices[j] += thread_local_q_matrices[i][j];
        }
    }

    // �����ʼ�ߵĴ��۲�������ȶ���
    VectorXd costs(E.rows());
    igl::parallel_for(E.rows(), [&](const int e) {
        double cost = e;
        RowVectorXd p(1, 3);
        shortest_edge_and_midpoint3(e, V, F, E, EMAP, EF, EI, PD2,PV2, q_matrices, cost, avg_edges_lenth, p);
        C.row(e) = p;
        costs(e) = cost;
        }, 10000);

    for (int e = 0; e < E.rows(); e++) {
        Q.emplace(costs(e), e, 0);
    }

    // ���ûص�����
    igl::decimate_pre_collapse_callback always_try;
    igl::decimate_post_collapse_callback never_care;
    igl::decimate_trivial_callbacks(always_try, never_care);



    cout << "Starting simplification..." << endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // ��ѭ����ֱ���ﵽĿ������
    while (F.rows() > target_faces && !Q.empty()) {
        int e, e1, e2, f1, f2;
        /*avg_edges_lenth = igl::avg_edge_length(V, F);*/
        // �����۵�������С�ı�
        if (collapse_least_cost_edge3(
            shortest_edge_and_midpoint3,
            always_try, never_care,
            V, F, E, EMAP, EF, EI, PD2,PV2, q_matrices, avg_edges_lenth,
            Q, EQ, C,
            e, e1, e2, f1, f2)) {
            num_collapsed++;
        }
        else
        {
            continue;
        }
        if (num_collapsed == (F.rows() - target_faces) / 2)break;
        // print every 500 times
        if (num_collapsed % 500 == 0) {
            cout << "Faces remaining: " << F.rows() << "/" << target_faces << endl;
        }
    }
    if (Q.size() == 0)cout << "queue is empty!" << endl;
    cout << "Cleaning up mesh before saving..." << endl;
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    cout << "  - Elapsed time: " << elapsed.count() << " seconds" << endl;

    
    MatrixXi F_compact;
    MatrixXd V_compact;
    Eigen::VectorXi I;
    igl::remove_unreferenced(V, F, V_compact, F_compact, I);
    cout << "Simplification completed. Collapsed " << num_collapsed << " edges." << endl;
    cout << "Final mesh: " << V_compact.rows() << " vertices, " << F_compact.rows() << " faces" << endl;


    if (!write_triangle_mesh(output_filename, V_compact, F_compact)) {
        cerr << "Failed to write mesh: " << output_filename << endl;
        return 1;
    }

    cout << "Simplified mesh saved to: " << output_filename << endl;

    return 0;

}


//libgl origin mesh simplication code (cost : edge length) 
// #include <igl/avg_edge_length.h>
// #include <igl/parula.h>
// #include <igl/per_corner_normals.h>
// #include <igl/per_face_normals.h>
// #include <igl/per_vertex_normals.h>
// #include <igl/principal_curvature.h>
// #include <igl/circulation.h>
// #include <igl/collapse_least_cost_edge.h>
// #include <igl/edge_flaps.h>
// #include <igl/decimate.h>
// #include <igl/shortest_edge_and_midpoint.h>
// #include <igl/decimate_trivial_callbacks.h>
// #include <igl/parallel_for.h>
// #include <igl/read_triangle_mesh.h>
// #include <igl/write_triangle_mesh.h>
// #include <igl/remove_unreferenced.h> // <-- �����������������
// #include <igl/cotmatrix.h>
// #include <igl/massmatrix.h>
// #include <igl/invert_diag.h>
// #include <Eigen/Core>
// #include <iostream>
// #include <set>
// #include <string>
// #include<chrono>
// int main(int argc, char* argv[])
// {
//    using namespace std;
//    using namespace Eigen;
//    using namespace igl;

//    // �������
//    if (argc < 4) {
//        cerr << "Usage: " << argv[0] << " <input_mesh> <output_mesh> <target_faces>" << endl;
//        cerr << "Example: " << argv[0] << " input.obj output.obj 1000" << endl;
//        cerr<<"input_mesh: "<<argv[1]<<endl;
//        return 1;
//    }

//    string input_filename = argv[1];
//    string output_filename = argv[2];
//    int target_faces = stoi(argv[3]);
   

//    cout << "Simplifying " << input_filename << " to " << target_faces << " faces..." << endl;
//    auto start_time = std::chrono::high_resolution_clock::now();
//    // ��ȡԭʼ����
//    MatrixXd OV, V;
//    MatrixXi OF, F;
//    if (!read_triangle_mesh(input_filename, OV, OF)) {
//        cerr << "Failed to load mesh: " << input_filename << endl;
//        return 1;
//    }

//    cout << "Original mesh: " << OV.rows() << " vertices, " << OF.rows() << " faces" << endl;

//    // ���Ŀ���������ڵ��ڵ�ǰ������ֱ�ӱ��沢�˳�
//    if (target_faces >= OF.rows()) {
//        cout << "Target face count is greater than or equal to current face count. No simplification needed." << endl;
//        if (!write_triangle_mesh(output_filename, OV, OF)) {
//            cerr << "Failed to write mesh: " << output_filename << endl;
//            return 1;
//        }
//        cout << "Mesh saved to: " << output_filename << endl;
//        return 0;
//    }

//    // ׼������������ݽṹ
//    F = OF;
//    V = OV;

//    VectorXi EMAP;
//    MatrixXi E, EF, EI;
//    igl::min_heap<std::tuple<double, int, int>> Q;
//    Eigen::VectorXi EQ;
//    MatrixXd C;
//    int num_collapsed = 0;

//    // ��ʼ�������ݽṹ
//    edge_flaps(F, E, EMAP, EF, EI);
//    C.resize(E.rows(), V.cols());
//    EQ = Eigen::VectorXi::Zero(E.rows());

//    // �����ʼ�ߵĴ��۲�������ȶ���
//    VectorXd costs(E.rows());
//    igl::parallel_for(E.rows(), [&](const int e) {
//        double cost = e;
//        RowVectorXd p(1, 3);
//        shortest_edge_and_midpoint(e, V, F, E, EMAP, EF, EI, cost, p);
//        C.row(e) = p;
//        costs(e) = cost;
//        }, 10000);

//    for (int e = 0; e < E.rows(); e++) {
//        Q.emplace(costs(e), e, 0);
//    }

//    // ���ûص�����
//    igl::decimate_pre_collapse_callback always_try;
//    igl::decimate_post_collapse_callback never_care;
//    igl::decimate_trivial_callbacks(always_try, never_care);

//    // ��ѭ����ֱ���ﵽĿ������
//    while (F.rows() > target_faces && !Q.empty()) {
//        int e, e1, e2, f1, f2;

//        // �����۵�������С�ı�
//        if (!collapse_least_cost_edge(
//            shortest_edge_and_midpoint,
//            always_try, never_care,
//            V, F, E, EMAP, EF, EI,
//            Q, EQ, C,
//            e, e1, e2, f1, f2)) {
//            continue;
//        }
//        num_collapsed++;
//        if (num_collapsed == (F.rows() - target_faces) / 2)break;
//        // ÿ�۵�1000�������һ�ν���
//        if (num_collapsed % 50000 == 0) {
//            cout << "Faces remaining: " << F.rows() << "/" << target_faces << endl;
//        }
       
//    }
//    if (Q.size() == 0)cout << "����Ϊ��" << endl;
//    cout << "Cleaning up mesh before saving..." << endl;
//    auto end_time = std::chrono::high_resolution_clock::now();
//    std::chrono::duration<double> elapsed = end_time - start_time;
//    cout << "  - Elapsed time: " << elapsed.count() << " seconds" << endl;
   
//    MatrixXi F_compact;
//    MatrixXd V_compact;
//    Eigen::VectorXi I; // I ��һ��ӳ�䣬I(j) ��ʾ�ɶ��� j ���¶����б��е�����
//    igl::remove_unreferenced(V, F, V_compact, F_compact, I);
//    cout << "Simplification completed. Collapsed " << num_collapsed << " edges." << endl;
//    cout << "Final mesh: " << V_compact.rows() << " vertices, " << F_compact.rows() << " faces" << endl;
//    F = F_compact;
//    V = V_compact;
//    // ����򻯺������
//    if (!write_triangle_mesh(output_filename, V, F)) {
//        cerr << "Failed to write mesh: " << output_filename << endl;
//        return 1;
//    }

//    cout << "Simplified mesh saved to: " << output_filename << endl;

//    return 0;
// }