// Offline replay; same PIQP implementation and settings as the planner.
#define main round14_legacy_replay_main
#include "replay_phase_e_qp.cpp"
#undef main
#include <chrono>
int main(int argc,char** argv) {
  if(argc!=2)return 2;
  try {
    ptree t;boost::property_tree::read_json(argv[1],t);
    piqp::SparseSolver<double> solver;auto& s=solver.settings();
    s.max_iter=t.get<int>("max_iter");s.eps_abs=t.get<double>("eps_abs");s.eps_rel=t.get<double>("eps_rel");
    s.kkt_solver=piqp::KKTSolver::sparse_ldlt;s.compute_timings=true;
    const auto P=matrix(t.get_child("P")),A=matrix(t.get_child("A")),G=matrix(t.get_child("G"));
    const auto c=vector(t.get_child("c")),b=vector(t.get_child("b")),hl=vector(t.get_child("h_l")),hu=vector(t.get_child("h_u")),xl=vector(t.get_child("x_l")),xu=vector(t.get_child("x_u"));
    const auto start=std::chrono::steady_clock::now();solver.setup(P,c,A,b,G,hl,hu,xl,xu);
    const auto status=solver.solve();const auto& info=solver.result().info;
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::cout<<std::setprecision(17)<<"{\"status\":\""<<piqp::status_to_string(status)<<"\",\"iterations\":"<<info.iter<<",\"primal_residual\":"<<info.primal_res<<",\"setup_solve_wall_ms\":"<<ms<<"}\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
}
