from web_app import generate_heatmap
import flask
app = flask.Flask(__name__)
with app.test_request_context('/api/generate', json={'player_id': 2544, 'season': '2023-24', 'player_name': 'LeBron James'}):
    res = generate_heatmap()
    print(res.get_data(as_text=True)[:500])
