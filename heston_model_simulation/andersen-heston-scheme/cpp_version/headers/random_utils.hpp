/**
 * @brief This script stores the random number generator, which would be used
 * throughout the scripts.
 *
 * @author Harsh Parikh
 */

#if !defined(RANDOM_UTILS_HPP)
#define RANDOM_UTILS_HPP

#include <random>

constexpr unsigned int SEED = 64; // Assiging the seed value. Can be changed as per
// user preference.

std::mt19937 rng(SEED);

#endif