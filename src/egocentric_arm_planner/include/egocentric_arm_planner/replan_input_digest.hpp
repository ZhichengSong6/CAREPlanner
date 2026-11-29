#pragma once
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <openssl/sha.h>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace egocentric_arm_planner {
// Canonical column-major indices; no struct padding, pointers or timestamps.
// All formal x86 archives share little-endian int64/IEEE-754 double encoding.
class ReplanInputDigest {
 public:
  ReplanInputDigest() {SHA256_Init(&context_);}
  void string(const std::string& value) {size(value.size());SHA256_Update(&context_,value.data(),value.size());}
  template<class D> void matrix(const Eigen::MatrixBase<D>& a) {
    size(a.rows());size(a.cols());
    for (Eigen::Index j=0;j<a.cols();++j)for (Eigen::Index i=0;i<a.rows();++i)number(a(i,j));
  }
  void sparse(const Eigen::SparseMatrix<double>& a) {
    size(a.rows());size(a.cols());size(a.nonZeros());
    for (int j=0;j<a.outerSize();++j)
      for (Eigen::SparseMatrix<double>::InnerIterator i(a,j);i;++i) {
        size(i.row());size(i.col());number(i.value());
      }
  }
  void number(double x) {SHA256_Update(&context_,&x,sizeof(x));}
  void size(std::int64_t x) {SHA256_Update(&context_,&x,sizeof(x));}
  std::string digest() const {
    auto copy=context_;unsigned char hash[SHA256_DIGEST_LENGTH];SHA256_Final(hash,&copy);
    std::ostringstream text;text<<std::hex<<std::setfill('0');
    for (auto c:hash)text<<std::setw(2)<<unsigned(c);
    return text.str();
  }
 private:
  SHA256_CTX context_;
};
}
