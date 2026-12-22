//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_RMCPATH_H
#define QMCPLUSPLUS_RMCPATH_H

#include "Particle/ParticleSet.h"

namespace qmcplusplus
{
/** A ring of configurations, independent of the working walker and its caches. */
class RMCPath
{
public:
  using Walker = ParticleSet::Walker_t;
  using Real   = QMCTraits::FullPrecRealType;

  struct Bead
  {
    Bead(const Walker& walker, size_t property_count)
        : positions(walker.R), properties(walker.getPropertyBase(), walker.getPropertyBase() + property_count)
    {}

    void load(Walker& walker) const
    {
      walker.R   = positions;
      walker.Age = age;
      std::copy(properties.begin(), properties.end(), walker.getPropertyBase());
    }

    Real energy() const { return properties[WalkerProperties::LOCALENERGY]; }

    ParticleSet::ParticlePos positions;
    std::vector<Real> properties;
    int age = 0;
  };

  RMCPath(int size, const Walker& seed, size_t property_count) : beads_(size, Bead(seed, property_count)) {}

  const Bead& head() const { return beads_[head_]; }
  const Bead& tail() const { return beads_[index(beads_.size() - 1)]; }
  const Bead& nextToTail() const { return beads_[index(beads_.size() - 2)]; }
  const Bead& center() const { return beads_[index((beads_.size() - 1) / 2)]; }

  void advance(const Walker& proposal)
  {
    head_              = index(beads_.size() - 1);
    auto& new_head     = beads_[head_];
    new_head.positions = proposal.R;
    std::copy_n(proposal.getPropertyBase(), new_head.properties.size(), new_head.properties.begin());
    new_head.age = 0;
  }

  void bounce()
  {
    ++beads_[head_].age;
    head_     = index(beads_.size() - 1);
    reversed_ = !reversed_;
  }

  int oldestBead() const
  {
    int age = 0;
    for (const auto& bead : beads_)
      age = std::max(age, bead.age);
    return age;
  }

private:
  size_t index(size_t offset) const { return (head_ + (reversed_ ? beads_.size() - offset : offset)) % beads_.size(); }

  std::vector<Bead> beads_;
  size_t head_   = 0;
  bool reversed_ = false;
};
} // namespace qmcplusplus

#endif
