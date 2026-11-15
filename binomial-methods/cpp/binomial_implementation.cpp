/**
 * @brief This script uses binomial method to calculate the value of an option.
 * The script can be used to calculate values of both American and European options.
 *
 * @author Harsh Parikh
 */

#include <iostream>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <stdexcept>

// To store the values of both call and put options simultaneously.
struct OptionPrice
{
    double call_option_value;
    double put_option_value;
};

// To store the exercise condition.
enum class exerciseType
{
    American,
    European
};

/**
 * Prices European and American call and put options
 * using the Cox-Ross-Rubinstein (CRR) binomial model.
 *
 * @param spot      Initial spot price.
 * @param strike    Strike price.
 * @param r         Continuously compounded risk-free rate.
 * @param sigma     Underlying volatility.
 * @param T         Time to maturity.
 * @param div       Continuous dividend yield.
 * @param N         Number of time steps.
 * @param exercise  American or European exercise.
 *
 * @return          Call and put option prices.
 */

OptionPrice calculateOptionValue(
    double spot,
    double strike,
    double r,
    double sigma,
    double T,
    double div,
    int N,
    exerciseType exercise)
{
    // Input validation.
    if (spot <= 0.0 || strike <= 0.0 ||
        sigma < 0.0 || T < 0.0 || N <= 0)
    {
        throw std::invalid_argument("Invalid option parameters.");
    }

    // Handle zero time to maturity.
    if (T == 0.0)
    {
        return {
            std::max(spot - strike, 0.0),
            std::max(strike - spot, 0.0)};
    }

    // Time increment.
    double dt = T / static_cast<double>(N);

    // CRR up and down factors.
    double u = std::exp(sigma * std::sqrt(dt));
    double d = 1.0 / u;

    // Risk-neutral probabilities, accounting for dividends.
    double p = (std::exp((r - div) * dt) - d) / (u - d);
    double q = 1.0 - p;

    if (p < 0.0 || p > 1.0) // Sanity check on risk neutral probabilities
    {
        throw std::invalid_argument(
            "Invalid risk-neutral probability. Increase N.");
    }

    // Initialising asset prices at maturity.
    std::vector<double> asset_prices(N + 1, 0.0);

    for (int i = 0; i <= N; ++i)
    {
        asset_prices[i] =
            spot * std::pow(u, i) * std::pow(d, N - i);
    }

    // Initialising call and put option values at maturity.
    std::vector<double> call_values(N + 1, 0.0);
    std::vector<double> put_values(N + 1, 0.0);

    // Calculating the terminal payoff.
    for (int i = 0; i <= N; ++i)
    {
        call_values[i] = std::max(asset_prices[i] - strike, 0.0);
        put_values[i] = std::max(strike - asset_prices[i], 0.0);
    }

    // Calculating the discount factor.
    double discount = std::exp(-r * dt);

    // Backward induction.
    for (int i = N - 1; i >= 0; --i)
    {
        for (int j = 0; j <= i; ++j)
        {
            // Current asset price at node (i,j).
            double current_price =
                spot * std::pow(u, j) * std::pow(d, i - j);

            // Continuation values.
            double call_continuation =
                discount * (p * call_values[j + 1] + q * call_values[j]);

            double put_continuation =
                discount * (p * put_values[j + 1] + q * put_values[j]);

            // Intrinsic values.
            double call_intrinsic =
                std::max(current_price - strike, 0.0);

            double put_intrinsic =
                std::max(strike - current_price, 0.0);

            // European exercise: continuation value only.
            // American exercise: maximum of intrinsic and continuation.
            if (exercise == exerciseType::American)
            {
                call_values[j] =
                    std::max(call_intrinsic, call_continuation);

                put_values[j] =
                    std::max(put_intrinsic, put_continuation);
            }
            else
            {
                call_values[j] = call_continuation;
                put_values[j] = put_continuation;
            }
        }
    }

    return {
        call_values[0],
        put_values[0]};
}

int main()
{
    double spot = 100.0;
    double strike = 100.0;
    double r = 0.05;
    double sigma = 0.20;
    double T = 3.0;
    double div = 0.02;
    int N = 1000;

    OptionPrice european = calculateOptionValue(
        spot, strike, r, sigma, T, div, N,
        exerciseType::European);

    OptionPrice american = calculateOptionValue(
        spot, strike, r, sigma, T, div, N,
        exerciseType::American);

    std::cout << "European Call: " << european.call_option_value << '\n';
    std::cout << "European Put:  " << european.put_option_value << '\n';

    std::cout << "American Call: " << american.call_option_value << '\n';
    std::cout << "American Put:  " << american.put_option_value << '\n';

    return 0;
}
