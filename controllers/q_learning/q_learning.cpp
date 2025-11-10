#include <webots/Supervisor.hpp>
#include <webots/Motor.hpp>
#include <webots/DistanceSensor.hpp>
#include <webots/Field.hpp>

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>
#include <string>
#include <random>
#include <algorithm>
#include <cmath>
#include <limits>
#include <ctime>

using namespace webots;
using namespace std;

// -------------------- Parámetros Q-Learning --------------------
const double ALPHA = 0.1;
const double GAMMA = 0.9;
double epsilon = 1.0;
const double EPSILON_DECAY = 0.995;
const double EPSILON_MIN = 0.01;

const string Q_TABLE_FILE = "q_table.txt";
const string EPSILON_FILE = "epsilon.txt";
const string LOG_FILE = "q_learning_log.txt";
const string RESULTS_FILE = "results.txt";

const int NUM_ACTIONS = 3;
const int MAX_STEPS_PER_EPISODE = 2000; 

std::default_random_engine rng((unsigned)time(nullptr));
std::ofstream logFile; 

// -------------------- Entorno / Robot (Sin cambios) --------------------
class EPuckEnv {
public:
    Supervisor *supervisor;
    Motor *leftMotor, *rightMotor;
    DistanceSensor *ps[8];
    DistanceSensor *gs[3];

    const string psNames[8] = {"ps0","ps1","ps2","ps3","ps4","ps5","ps6","ps7"};
    const string gsNames[3] = {"gs0","gs1","gs2"};

    const int TIME_STEP;
    const double MAX_SPEED = 6.28;
    const double DIST_OBSTACLE_THRESHOLD = 100.0;

    const int START_MIN = 450;
    const int START_MAX = 500;
    const int END_MIN = 200;
    const int END_MAX = 300;

    EPuckEnv(int ts = 64) : TIME_STEP(ts) {
        supervisor = new Supervisor();
        leftMotor = supervisor->getMotor("left wheel motor");
        rightMotor = supervisor->getMotor("right wheel motor");
        leftMotor->setPosition(INFINITY);
        rightMotor->setPosition(INFINITY);
        leftMotor->setVelocity(0.0);
        rightMotor->setVelocity(0.0);
        for (int i = 0; i < 8; ++i) {
            ps[i] = supervisor->getDistanceSensor(psNames[i]);
            if (ps[i]) ps[i]->enable(TIME_STEP);
        }
        for (int i = 0; i < 3; ++i) {
            gs[i] = supervisor->getDistanceSensor(gsNames[i]);
            if (gs[i]) gs[i]->enable(TIME_STEP);
        }
        supervisor->step(TIME_STEP);
    }

    ~EPuckEnv() {
        delete supervisor;
    }

    vector<double> readPS() {
        vector<double> v(8, 0.0);
        for (int i=0;i<8;i++) if (ps[i]) v[i] = ps[i]->getValue();
        return v;
    }

    vector<int> readGS() {
        vector<int> v(3, 0);
        for (int i=0;i<3;i++) if (gs[i]) v[i] = (int)round(gs[i]->getValue());
        return v;
    }

    string getStateKey() {
        vector<double> psv = readPS();
        bool left = psv[5] > DIST_OBSTACLE_THRESHOLD;
        bool front = psv[0] > DIST_OBSTACLE_THRESHOLD || psv[7] > DIST_OBSTACLE_THRESHOLD;
        bool right = psv[2] > DIST_OBSTACLE_THRESHOLD;
        std::stringstream ss;
        ss << left << "-" << front << "-" << right;
        return ss.str();
    }
    
    void applyAction(int action) {
        leftMotor->setPosition(INFINITY);
        rightMotor->setPosition(INFINITY);

        if (action == 0) {
            leftMotor->setVelocity(MAX_SPEED);
            rightMotor->setVelocity(MAX_SPEED);
            supervisor->step(TIME_STEP); 
        } else {
            Node *self = supervisor->getSelf();
            if (!self) { 
                 if (action == 1) { leftMotor->setVelocity(-MAX_SPEED*0.5); rightMotor->setVelocity(MAX_SPEED*0.5); }
                 else { leftMotor->setVelocity(MAX_SPEED*0.5); rightMotor->setVelocity(-MAX_SPEED*0.5); }
                 for (int i=0; i<20; i++) supervisor->step(TIME_STEP); 
            } else {
                Field *rotField = self->getField("rotation");
                const double *rot_before = rotField->getSFRotation();
                double angle_before = rot_before[3];
                auto normAngle = [](double a)->double {
                    while (a > M_PI) a -= 2*M_PI;
                    while (a <= -M_PI) a += 2*M_PI;
                    return a;
                };
                angle_before = normAngle(angle_before);
                double turnSpeed = 0.6 * MAX_SPEED;
                if (action == 1) { leftMotor->setVelocity(-turnSpeed); rightMotor->setVelocity(turnSpeed); }
                else { leftMotor->setVelocity(turnSpeed); rightMotor->setVelocity(-turnSpeed); }
                const double TARGET = M_PI/2.0;
                const double TOL = 0.05; 
                int safety = 0;
                while (supervisor->step(TIME_STEP) != -1) {
                    const double *rot_now = rotField->getSFRotation();
                    double angle_now = normAngle(rot_now[3]);
                    double delta = normAngle(angle_now - angle_before);
                    if (action == 1) {
                        if (delta >= TARGET - TOL) break;
                    } else {
                        if (delta <= -TARGET + TOL) break;
                    }
                    if (++safety > 200) break; 
                }
            }
            leftMotor->setVelocity(0.0);
            rightMotor->setVelocity(0.0);
        }
    }

    pair<double,bool> getRewardAndDone(int lastAction, const string& currentState) {
        vector<int> floor = readGS();
        int reward = -1; 
        bool done = false;
        bool esEnd = (floor[0] >= END_MIN && floor[0] <= END_MAX) &&
                     (floor[1] >= END_MIN && floor[1] <= END_MAX) &&
                     (floor[2] >= END_MIN && floor[2] <= END_MAX);
        if (esEnd) {
            reward = 1000;
            done = true;
        } else if (currentState != "0-0-0") { 
            if (lastAction == 0) {
                reward = -100;
            } else {
                reward = -1; 
            }
            done = false; 
        } 
        return make_pair(reward, done);
    }
};

// -------------------- Q-Learning Agent (Con corrección) --------------------
class QAgent {
public:
    map<string, vector<double>> qtable;
    double epsilon_local;
    std::uniform_real_distribution<double> uni;
    std::uniform_int_distribution<int> actionDist;

    QAgent() :
        epsilon_local(epsilon),
        uni(0.0, 1.0),
        actionDist(0, NUM_ACTIONS-1)
    {
        loadEpsilon();
        loadQTable();
        logFile.open(LOG_FILE, ios::app); 
        log("=== Nuevo Episodio Iniciado ===");
    }

    ~QAgent() {
        saveQTable();
        saveEpsilon();
        if (logFile.is_open()) logFile.close();
    }

    void log(const string &s) {
        cout << s << endl;
        if (logFile.is_open()) {
            logFile << s << endl;
            logFile.flush();
        }
    }

    void ensureState(const string &s) {
        if (qtable.find(s) == qtable.end()) qtable[s] = vector<double>(NUM_ACTIONS, 0.0);
    }

    int chooseAction(const string &s) {
        ensureState(s);
        if (uni(rng) < epsilon_local) {
            return actionDist(rng);
        } else {
            auto &vec = qtable[s];
            return (int)(distance(vec.begin(), max_element(vec.begin(), vec.end())));
        }
    }

    // --- INICIO DE LA CORRECCIÓN 1 ---
    void updateQ(const string &s, int a, double r, const string &s2, bool terminal) {
        ensureState(s2);
        double oldQ = qtable[s][a];
        double maxNext = terminal ? 0.0 : *max_element(qtable[s2].begin(), qtable[s2].end());
        // Se usan las constantes globales ALPHA y GAMMA
        double newQ = oldQ + ALPHA * (r + GAMMA * maxNext - oldQ);
        qtable[s][a] = newQ;
    }
    // --- FIN DE LA CORRECCIÓN 1 ---

    void saveQTable() {
        ofstream f(Q_TABLE_FILE);
        for (auto &p : qtable) {
            f << p.first;
            for (double v : p.second) f << "," << v;
            f << "\n";
        }
        f.close();
    }
    void loadQTable() {
        ifstream f(Q_TABLE_FILE);
        if (!f.is_open()) return;
        string line;
        while (getline(f, line)) {
            if (line.empty()) continue;
            stringstream ss(line);
            string key;
            getline(ss, key, ',');
            vector<double> vals;
            string token;
            while (getline(ss, token, ',')) {
                try { vals.push_back(stod(token)); } catch(...) { vals.push_back(0.0); }
            }
            if ((int)vals.size() < NUM_ACTIONS) vals.resize(NUM_ACTIONS, 0.0);
            qtable[key] = vals;
        }
        f.close();
    }

    void saveEpsilon() {
        ofstream f(EPSILON_FILE);
        f << epsilon_local;
        f.close();
    }
    void loadEpsilon() {
        ifstream f(EPSILON_FILE);
        if (!f.is_open()) return;
        f >> epsilon_local;
        f.close();
    }
};

// -------------------- Main (Con corrección) --------------------
int main(int argc, char **argv) {
    // 1. Inicializar
    EPuckEnv env;
    QAgent agent;

    int step_counter = 0;
    double total_reward = 0.0; 

    // 2. Bucle del Episodio
    while (env.supervisor->step(env.TIME_STEP) != -1) {
        
        // 2a. Obtener estado actual
        string state = env.getStateKey();
        vector<int> gs_values = env.readGS();

        // 2b. Elegir acción
        int action = agent.chooseAction(state);

        // 2c. Imprimir ANTES de actuar
        string actionName;
        if (action == 0) actionName = "Avanzar";
        else if (action == 1) actionName = "Girar Izquierda";
        else actionName = "Girar Derecha";
        
        // 2d. Aplicar acción
        env.applyAction(action);
        step_counter++;

        // 2e. Obtener resultado (nuevo estado y recompensa)
        // --- INICIO DE LA CORRECCIÓN 2 ---
        // Reemplazar C++17 'auto [reward, done] = ...'
        std::pair<double, bool> result = env.getRewardAndDone(action, state);
        double reward = result.first;
        bool done = result.second;
        // --- FIN DE LA CORRECCIÓN 2 ---
        
        string nextState = env.getStateKey();
        
        total_reward += reward; 

        // 2f. Aprender
        agent.updateQ(state, action, reward, nextState, done);
        
        // 2g. Imprimir DESPUÉS de actuar
        agent.log("Paso: " + to_string(step_counter) + 
                  " | S: " + state + 
                  " | A: " + actionName +
                  " | R: " + to_string(reward) +
                  " | R_Total: " + to_string(total_reward) +
                  " | S_Suelo: [" + to_string(gs_values[2]) + "," + to_string(gs_values[0]) + "," + to_string(gs_values[1]) + "]");

        // 2h. Comprobar fin de episodio
        if (done || step_counter > MAX_STEPS_PER_EPISODE) {
            string reason = done ? "Meta" : "Tiempo Límite";
            agent.log("Episodio terminado (" + reason + "). Pasos: " + to_string(step_counter) + " Puntaje Final: " + to_string(total_reward));
            
            if (done) { 
                int episode_num = (int)round(log(agent.epsilon_local) / log(EPSILON_DECAY));
                ofstream results_file;
                results_file.open(RESULTS_FILE, ios::app);
                results_file << "Episodio: " << episode_num
                             << ", Pasos: " << step_counter
                             << ", Puntaje: " << total_reward << "\n";
                results_file.close();
            }
            
            agent.epsilon_local = max(EPSILON_MIN, agent.epsilon_local * EPSILON_DECAY);
            agent.saveQTable();
            agent.saveEpsilon();
            
            env.supervisor->worldReload(); 
            break; 
        }
        
        state = nextState;
    }

    return 0;
}