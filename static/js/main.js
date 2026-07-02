/**
 * Rising Waters JS Library
 * Handles form loading indicators, slider updates, and UI micro-interactions.
 */

document.addEventListener('DOMContentLoaded', function() {
    // 1. Slider and Input Box Synchronizer
    const syncSliders = [
        { sliderId: 'annual_rainfall_range', inputId: 'annual_rainfall' },
        { sliderId: 'seasonal_rainfall_range', inputId: 'seasonal_rainfall' },
        { sliderId: 'cloud_visibility_range', inputId: 'cloud_visibility' },
        { sliderId: 'temperature_range', inputId: 'temperature' },
        { sliderId: 'humidity_range', inputId: 'humidity' },
        { sliderId: 'pressure_range', inputId: 'pressure' },
        { sliderId: 'wind_speed_range', inputId: 'wind_speed' }
    ];

    syncSliders.forEach(pair => {
        const slider = document.getElementById(pair.sliderId);
        const input = document.getElementById(pair.inputId);

        if (slider && input) {
            // Update input box value when slider moves
            slider.addEventListener('input', function() {
                input.value = this.value;
            });

            // Update slider position when input box changes
            input.addEventListener('input', function() {
                // Ensure value stays within bounds before syncing
                const val = parseFloat(this.value);
                const min = parseFloat(slider.min);
                const max = parseFloat(slider.max);
                
                if (!isNaN(val) && val >= min && val <= max) {
                    slider.value = val;
                }
            });
        }
    });

    // 2. Show Loader Overlay on Form Submit
    const predictionForm = document.getElementById('prediction-form');
    const loaderOverlay = document.getElementById('loader-overlay');

    if (predictionForm && loaderOverlay) {
        predictionForm.addEventListener('submit', function(e) {
            // HTML5 validation check
            if (predictionForm.checkValidity()) {
                loaderOverlay.classList.remove('d-none');
            }
        });
    }

    // Contact form loader (simple transition effect)
    const contactForm = document.getElementById('contact-form');
    if (contactForm && loaderOverlay) {
        contactForm.addEventListener('submit', function(e) {
            if (contactForm.checkValidity()) {
                loaderOverlay.classList.remove('d-none');
            }
        });
    }

    // 3. Auto-Dismiss Alert Messages
    const alertElements = document.querySelectorAll('.alert-dismissible');
    alertElements.forEach(alert => {
        setTimeout(() => {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000); // closes after 5 seconds
    });
});
