"""The logo as data URIs for the dashboard page: the three-colour mark, drawn in the code, light and dark."""
import base64


def _logo_uri(blue, yellow, green):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 76 56"><path fill="{blue}" d="M16 0h32l16 28-16 28H16L0 28z"/>'
           f'<path fill="{yellow}" d="M28 0h32l16 28-16 28H28L12 28z"/><path fill="{green}" d="M28 0h20l16 28-16 28H28L12 28z"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
LOGO_URI_LIGHT = _logo_uri("#00a0dc", "#ffd600", "#008600"); LOGO_URI_DARK = _logo_uri("#2fa9e0", "#f2cc0c", "#2e9e4a")
