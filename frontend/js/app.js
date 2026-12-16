
/* =========================================
   REVIEWLENS — DASHBOARD JAVASCRIPT
========================================= */

// Sample dashboard data
// These values are illustrative, not real application history.

const dashboardData = {
    positive: 929,
    negative: 355
};

// Calculate total reviews
const totalReviews =
    dashboardData.positive + dashboardData.negative;

// Update statistics
document.getElementById("total-reviews").textContent =
    totalReviews.toLocaleString("en-US");

document.getElementById("positive-reviews").textContent =
    dashboardData.positive.toLocaleString("en-US");

document.getElementById("negative-reviews").textContent =
    dashboardData.negative.toLocaleString("en-US");


// Create sentiment distribution chart
const chartCanvas = document.getElementById("sentimentChart");

if (chartCanvas && typeof Chart !== "undefined") {

    new Chart(chartCanvas, {
        type: "doughnut",

        data: {
            labels: ["Positive", "Negative"],

            datasets: [{
                data: [
                    dashboardData.positive,
                    dashboardData.negative
                ],

                backgroundColor: [
                    "#10B981",
                    "#F05265"
                ],

                borderWidth: 0,
                hoverOffset: 8,
                borderRadius: 5,
                spacing: 4
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "72%",

            plugins: {
                legend: {
                    position: "bottom",

                    labels: {
                        usePointStyle: true,
                        pointStyle: "circle",
                        padding: 22,

                        font: {
                            size: 11,
                            family: "Inter"
                        },

                        color: "#64748B"
                    }
                },

                tooltip: {
                    backgroundColor: "#101827",
                    padding: 12,
                    cornerRadius: 8,

                    callbacks: {
                        label: function(context) {
                            const value = context.raw;

                            const percentage =
                                ((value / totalReviews) * 100).toFixed(1);

                            return ` ${context.label}: ${value} (${percentage}%)`;
                        }
                    }
                }
            }
        }
    });

} else {
    console.error("Chart.js or sentimentChart canvas not available.");
}

console.log("ReviewLens dashboard initialized successfully.");
