/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsTransformedLp.h
 * @brief LP transformations useful for cutting plane separation. This includes
 * bound substitution with simple and variable bounds, handling of slack
 * variables, flipping the complementation of integers.
 */

#ifndef MIP_HIGHS_TRANSFORMED_LP_H_
#define MIP_HIGHS_TRANSFORMED_LP_H_

#include <memory>
#include <vector>

#include "lp_data/HConst.h"
#include "mip/HighsImplications.h"
#include "util/HighsCDouble.h"
#include "util/HighsSparseVectorSum.h"
#include "util/HighsType.h"

class HighsLpAggregator;
class HighsLpRelaxation;

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
class HighsTransformedLp {
 private:
  const HighsLpRelaxation& lprelaxation;
  const HighsDomain& globaldom_;

  std::vector<std::pair<HighsInt, HighsImplications::VarBound>> bestVub;
  std::vector<std::pair<HighsInt, HighsImplications::VarBound>> bestVlb;
  std::vector<double> simpleLbDist;
  std::vector<double> simpleUbDist;
  std::vector<double> lbDist;
  std::vector<double> ubDist;
  std::vector<double> boundDist;
  enum class BoundType : uint8_t {
    kUnused,
    kSimpleUb,
    kSimpleLb,
    kVariableUb,
    kVariableLb,
  };
  std::vector<BoundType> boundTypes;
  HighsSparseVectorSum vectorsum;

  // For each LP row, the size of the products that are rounded if it is in an
  // aggregation with weight 1. Negative until it is needed
  std::vector<double> lpRowTerms;
  size_t lpRowTermsBoundChanges = 0;

  double computeLpRowTerms(HighsInt row) const;

  // What transform() makes of a column with a positive coefficient, and at the
  // next position of one with a negative one. Stored on first use by screen()
  // and transform()
  enum class ScreenKind : uint8_t {
    kContinuous,  // replaced by a simple bound and a slack, or by its value
    kVariable,    // replaced by a variable bound and a slack
    kInteger,     // shifted or complemented to a simple bound
    kFree,        // transform() gives up
    kOther,       // left to transform()
    kUnknown,     // not stored yet
  };
  struct ScreenTerm {
    double constant;  // the bound, or the constant of the variable bound
    double value;     // of the shifted integer or the slack at the LP solution
    double range;     // upper bound of the shifted integer or the slack
    double weight;    // fraction of the value of an integer, 1 for a slack
  };
  struct ScreenVarBound {
    HighsInt col;
    double coef;
  };
  std::vector<ScreenKind> screenKinds;
  std::unique_ptr<ScreenTerm[]> screenTerms;
  std::unique_ptr<ScreenVarBound[]> screenVarBounds;
  std::vector<HighsInt> screenCutSlacks;
  HighsInt screenDomainChanges = -1;
  std::vector<double> screenSums;
  std::vector<HighsInt> screenTouched;
  std::vector<HighsInt> screenPositions;
  std::vector<std::pair<double, double>> screenFractions;

  void refreshScreenTerms();

  void setScreenTerms(HighsInt col);

  // What the rows of a path subtract from their right hand sides for a column,
  // per unit of its coefficient. Stored on first use by boundPathRhs()
  struct PathTerm {
    double value;
    double radius;  // the most by which value is off, or negative
    HighsInt
        varBounds;  // number of variable bounds that may replace the column
  };
  std::vector<PathTerm> pathTerms;
  std::vector<HighsInt> pathCutSlacks;
  HighsInt pathDomainChanges = -1;

  void setPathTerm(HighsInt col);

 public:
  // Result of screen()
  enum class Screen : uint8_t {
    kOpen,       // the row may give a cut
    kNoCut,      // it gives none
    kNoCutDraw,  // it gives none, and generateCut() would draw a random number
  };
  HighsTransformedLp(const HighsLpRelaxation& lprelaxation,
                     HighsImplications& implications,
                     const HighsDomain& globaldom);

  double boundDistance(HighsInt col) const { return boundDist[col]; }

  bool transform(std::vector<double>& vals, std::vector<double>& upper,
                 std::vector<double>& solval, std::vector<HighsInt>& inds,
                 double& rhs, bool& integralPositive, bool preferVbds = false,
                 bool enforceSameBds = false);

  /// checks without transforming a base row whether HighsCutGeneration can
  /// still find a cut that is violated by the LP solution
  Screen screen(const std::vector<HighsInt>& inds,
                const std::vector<double>& vals, double rhs);

  /// bounds the right hand side that transform() gives a row of a path with
  /// enforceSameBds, whatever bounds the rows before it use. Returns false if
  /// it can't, or if transform() would tighten a variable bound
  bool boundPathRhs(const std::vector<HighsInt>& inds,
                    const std::vector<double>& vals, double rhs, double& lower,
                    double& upper);

  bool untransform(std::vector<double>& vals, std::vector<HighsInt>& inds,
                   double& rhs, bool integral = false);

  /// the size of all products that are rounded to make the current aggregation,
  /// to transform it and to transform it back. It bounds the rounding errors
  double getTerms(const HighsLpAggregator& lpAggregator);

  const HighsDomain& getGlobaldom() const { return globaldom_; }

  void initMultiRowTransform() {
    boundTypes.assign(boundTypes.size(), BoundType::kUnused);
  }
};

#endif
