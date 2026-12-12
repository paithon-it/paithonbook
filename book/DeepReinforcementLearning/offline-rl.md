---
titolo_ricerca: "Offline reinforcement learning: da dati fissi"
descrizione: "Come si impara una policy da un archivio di dati senza interagire
  con l'ambiente: azioni mai viste, BCQ, CQL, IQL e il Decision Transformer."
---
# Offline reinforcement learning: imparare da dati fissi

Nel 2018 un gruppo dell'Imperial College di Londra ha addestrato un sistema per
la cura della sepsi, un'infezione che si diffonde in tutto l'organismo e fa
crollare la pressione. Il sistema, chiamato *AI Clinician*
{cite}`komorowski2018clinician`, ha il compito di suggerire, per un paziente in
terapia intensiva, quanti liquidi e quanto farmaco somministrare per sostenere
la pressione.

*AI Clinician* non ha mai provato una terapia su un malato vero: ha imparato
dall'archivio dei ricoveri passati, che registra le decisioni prese dai medici
e ciò che ne è seguito. Non c'era altra strada, perché nessun comitato etico
autorizzerebbe un agente a somministrare farmaci «a caso» per esplorare, come
fa il Q-learning in un videogioco. Per la stessa ragione nessuno lascerebbe un
agente sterzare a caso al volante di un'auto, o proporre acquisti assurdi a
milioni di utenti per misurarne la reazione.

Eppure gli agenti del Q-learning e del gradiente di policy imparano proprio in
questo modo: esplorano l'ambiente, provano le azioni e correggono i propri
errori. Il **reinforcement learning offline** (o *batch RL*) affronta il caso
opposto, più difficile: si tratta di [imparare la migliore strategia possibile
*senza mai interagire con l'ambiente*]{.pt-matita}, disponendo solo di un
registro di esperienze già accadute {cite}`levine2020offline`.

## Imparare da un archivio, non dall'esperienza

`````{tab} Elementare

Ai fornelli si impara assaggiando: aggiusti il sale, rifai il piatto, e ogni
tentativo ti dà un riscontro nuovo. Con i quaderni di ricette di tua nonna
questo non è possibile. Hai solo un archivio chiuso, cioè ciò che lei ha
cucinato negli anni con i risultati ottenuti, e da lì devi ricavare la ricetta
migliore senza poter provare nulla di persona.

L'RL offline corrisponde alla seconda situazione. In passato qualcuno ha agito
nell'ambiente seguendo una propria strategia (ad esempio un medico, un
guidatore o un vecchio algoritmo di raccomandazione) e ha lasciato un diario:
«in questa situazione ho fatto questo, ed è successo quello». L'agente riceve
solo il diario. Non può tornare indietro a chiedere «e se avessi fatto
diversamente?», e deve quindi imparare da ciò che è scritto.

`````

`````{tab} Superiore

Formalmente disponiamo di un dataset fisso di transizioni

$$
\mathcal{D} = \big\{\, (s_i,\, a_i,\, r_i,\, s'_i) \,\big\}_{i=1}^{N},
$$

raccolto da una o più **policy comportamentali** (*behavior policy*)
$\pi_\beta$, di cui in genere non conosciamo la forma esplicita. Il dataset
non viene mai ampliato: durante l'addestramento non avviene alcuna nuova
interazione con l'ambiente. L'obiettivo resta quello consueto, cioè trovare
una policy $\pi$ che massimizzi il ritorno atteso scontato
$\mathbb{E}\big[\sum_t \gamma^t
r_t\big]$, ma va raggiunto *dentro il supporto* di $\mathcal{D}$, restando
nella zona di stati e azioni che i dati coprono.

Nel caso online il Q-learning e i metodi a gradiente di policy presuppongono
di poter *provare* le proprie ipotesi, e sono le prove a correggere le stime
sbagliate. Senza le prove cambia la natura del problema, e cambia anche la
valutazione: una policy appresa offline va valutata sull'archivio stesso, e
questo è il problema della **valutazione off-policy** (*off-policy
evaluation*).

La stima più semplice ripesa i ritorni osservati con il rapporto di importance
sampling della {doc}`sezione sui metodi Monte Carlo
</ReinforcementLearning/monte-carlo>`, $\prod_t \pi(a_t\mid
s_t)/\pi_\beta(a_t\mid s_t)$. Questa stima richiede di conoscere
$\pi_\beta$, e la sua varianza esplode al crescere dell'orizzonte.
L'alternativa consiste nello stimare $Q^\pi$ sui dati (*fitted Q evaluation*),
ma eredita l'errore di estrapolazione descritto in «Il buco nero delle azioni
mai viste». La valutazione di *AI Clinician* ricorreva all'importance
sampling, ed è stata criticata per questa ragione: il metodo assegna un peso
quasi nullo alle traiettorie in cui la policy appresa si comporta in modo
molto diverso dai medici, qualunque ne fosse l'esito per il paziente
{cite}`jeter2019ai`.

`````

A prima vista il problema sembra facile, per una ragione già incontrata nella
{doc}`sezione su DQN <dqn>`: il Q-learning è *off-policy*, cioè il suo
bersaglio stima il valore della policy greedy, mentre i dati possono venire da
un'altra policy. Un algoritmo con questa proprietà dovrebbe saper imparare
anche da partite giocate da altri e concluse da tempo: basterebbe addestrarlo
sull'archivio $\mathcal{D}$ invece che sulle esperienze raccolte durante
l'addestramento.

[Applicato in questo modo, però, il metodo può fallire gravemente]{.pt-matita}.
Fujimoto e colleghi lo mostrano su un compito di controllo continuo, e il
fallimento si verifica perfino quando l'archivio è stato generato da un agente
che, da quelle stesse esperienze, impara con successo {cite}`fujimoto2019off`.
Con archivi enormi e vari, invece, gli stessi metodi possono superare l'agente
che ha prodotto i dati. Succede sulla maggior parte dei giochi Atari, quando
l'archivio contiene i cinquanta milioni di transizioni che un DQN accumula
durante tutto il suo addestramento su un gioco {cite}`agarwal2020optimistic`.
Il nucleo dell'RL offline sta nel capire *quando* e *perché* l'archivio fa
fallire il metodo.

## Il buco nero delle azioni mai viste

Il fallimento nasce dalla differenza fra le azioni presenti nell'archivio e
quelle che l'agente, mentre impara, vorrebbe compiere. È la stessa differenza
incontrata nella {doc}`sezione sull'imitazione <imitazione>`, quando l'allievo
finiva in stati che le dimostrazioni dell'esperto non coprivano, e ha un nome
tecnico: **spostamento di distribuzione** (*distributional shift*).

`````{tab} Elementare

Torniamo ai quaderni della nonna, e supponi che in tanti decenni ai fornelli
lei non abbia *mai* messo il peperoncino in un piatto. Nei quaderni, quindi,
alla voce «peperoncino» non c'è nulla. Se ora ti chiedessero «quanto sarebbe
buono questo risotto con tre cucchiai di peperoncino?», la risposta onesta
sarebbe «non ne ho idea».

Un modello ingenuo, però, quando deve indovinare dà comunque un numero, e a
volte, per un puro caso dei suoi calcoli interni, dà un numero *altissimo*:
«Risotto al peperoncino: buonissimo, dieci e lode.»

L'agente sceglie sempre l'azione con il voto più alto: se un voto
gonfiato per errore cade su un'azione mai provata, sceglie quella. Non
può cucinare il piatto per scoprire che è immangiabile, e il voto sbagliato
non viene mai corretto; anzi, contagia anche le stime vicine. Quando le azioni
si possono provare, come in un gioco, l'errore viene smascherato; qui resta e
fa danni.

`````

`````{tab} Superiore

Consideriamo il target del Q-learning,
$y = r + \gamma \max_{a'} Q_\theta(s', a')$. Il problema sta nell'operatore
$\max_{a'}$, che spazia su *tutte* le azioni, comprese quelle che $\pi_\beta$
non ha mai eseguito in $s'$. Su queste azioni, dette **fuori distribuzione**
(*out-of-distribution*, OOD), la rete $Q_\theta$ non ha mai visto dati e può
solo estrapolare. Gli errori di estrapolazione sono casuali, ma il $\max$
non lo è: seleziona sistematicamente i valori più alti, cioè le sovrastime. Ne
segue che il target è gonfiato, che la policy insegue le azioni OOD e che, per
bootstrapping, il valore sovrastimato si propaga all'indietro agli altri
stati.

Nell'RL online questo circolo si interrompe: eseguendo l'azione sopravvalutata
l'agente osserva la ricompensa vera, che è bassa, e la stima si corregge.
Offline la correzione non arriva mai, perché non c'è nuova interazione, e
l'errore può crescere senza limiti.

Fujimoto e colleghi hanno mostrato che questo **errore di estrapolazione**
(*extrapolation error*) è la ragione per cui gli algoritmi off-policy standard
possono crollare su dati fissi {cite}`fujimoto2019off`. Ad esempio, DDPG
addestrato su un archivio di un milione di transizioni resta molto al di
sotto dell'agente che lo ha raccolto, anche quando i due imparano dagli stessi
dati, e le sue stime oscillano o divergono. Questo crollo, però, non è
inevitabile. Agarwal e colleghi mostrano che su archivi grandi e vari, come
tutta l'esperienza di un DQN (cinquanta milioni di transizioni per gioco), due
varianti di DQN addestrate offline superano il DQN completamente addestrato
sulla maggior parte dei giochi Atari {cite}`agarwal2020optimistic`. Le due
varianti sono QR-DQN, che stima una distribuzione di ritorni, e REM, che
combina un insieme di teste di valore.

In generale, il peso dell'estrapolazione dipende da quanto l'archivio copre le
azioni che la policy appresa vorrà compiere. Tutti i rimedi hanno lo stesso
obiettivo: non fidarsi delle azioni che stanno fuori dal supporto dei dati.

`````

Prima dei rimedi, osserviamo il fenomeno in un esempio in miniatura. L'azione
è un numero solo, compreso fra $-1$ e $+1$, che rappresenta la posizione dello
sterzo. Il voto vero di ogni posizione è noto, perché lo definiamo noi: è una
penalità con il segno cambiato, e la penalità misura quanto la posizione si
allontana da quella perfetta. La posizione perfetta è $+0{,}3$: lì la penalità
è nulla e il voto vale $0$, mentre ogni altra posizione riceve una penalità
tanto più grande quanto più è lontana. Il voto massimo è quindi zero, e tutti
gli altri voti sono numeri negativi.

Chi ha raccolto i dati, però, è stato prudente: ha provato soltanto le
posizioni comprese fra $-1{,}0$ e $-0{,}2$, quaranta volte in tutto, e
l'azione migliore nell'archivio non c'è. Il programma adatta una curva a quei
quaranta punti e la usa per dare un voto a tutte le azioni, comprese quelle
mai provate.

```python
import numpy as np
rng = np.random.default_rng(0)

# Valore-azione "vero": una parabola con l'ottimo in a = 0.3
def Q_vero(a):
    return -(a - 0.3) ** 2

# La policy comportamentale ha esplorato solo azioni "prudenti" in [-1.0, -0.2]:
# il dataset NON contiene mai l'azione ottima.
a_dati = rng.uniform(-1.0, -0.2, size=40)
q_dati = Q_vero(a_dati) + rng.normal(0, 0.01, size=a_dati.shape)

# Stimiamo Q con un modello flessibile (polinomio di grado 5) sui soli dati.
coeff = np.polyfit(a_dati, q_dati, deg=5)
Q_stima = np.poly1d(coeff)

azioni = np.linspace(-1, 1, 201)                 # candidate su TUTTO lo spazio

# (1) max naive: nessun vincolo, come nel Q-learning off-policy classico
a_naive = azioni[np.argmax(Q_stima(azioni))]
print(f"naive     : a*={a_naive:+.2f}  Q_stimato={Q_stima(a_naive):+.2f}  "
      f"Q_vero={Q_vero(a_naive):+.2f}")

# (2) max vincolato al supporto dei dati (idea alla base di BCQ)
in_supp = (azioni >= a_dati.min()) & (azioni <= a_dati.max())
a_vinc = azioni[in_supp][np.argmax(Q_stima(azioni[in_supp]))]
print(f"vincolato : a*={a_vinc:+.2f}  Q_stimato={Q_stima(a_vinc):+.2f}  "
      f"Q_vero={Q_vero(a_vinc):+.2f}")

# (3) e con una retta al posto della curva flessibile, senza vincolo
Q_retta = np.poly1d(np.polyfit(a_dati, q_dati, deg=1))
a_retta = azioni[np.argmax(Q_retta(azioni))]
print(f"retta     : a*={a_retta:+.2f}  Q_stimato={Q_retta(a_retta):+.2f}  "
      f"Q_vero={Q_vero(a_retta):+.2f}")
```

```text
naive     : a*=+1.00  Q_stimato=+30.11  Q_vero=-0.49
vincolato : a*=-0.21  Q_stimato=-0.25  Q_vero=-0.26
retta     : a*=+1.00  Q_stimato=+2.06  Q_vero=-0.49
```

L'uscita mostra che il voto più alto cade sullo sterzo tutto a destra, una
posizione che nessuno ha mai provato: lì la curva promette $+30{,}1$, mentre
il valore vero è $-0{,}49$ e il voto migliore possibile vale zero.

```{figure} ../figures/supporto-dei-dati.svg
:name: fig-supporto-dei-dati
:alt: "Grafico del voto in funzione della posizione dello sterzo, da meno uno a più uno. Una fascia ocra copre il tratto da −1,00 a −0,20, il supporto dei dati, e dentro ci sono i quaranta punti osservati. La curva teal del voto vero è una parabola che ha il suo massimo, zero, in +0,30, cerchiato perché quella mossa nell’archivio non c’è. La curva terracotta stimata sui quaranta punti li segue dentro la fascia, e appena ne esce impenna e lascia il riquadro, salendo fino a +30,1 in più uno, dove il voto vero è −0,49. Cercando il massimo dentro la fascia si sceglie invece −0,21, dove stima −0,25 e valore vero −0,26 coincidono."
:width: 92%

Dentro la fascia ocra, dove si trovano i quaranta punti, la curva stimata e
quella vera si sovrappongono; appena fuori la stimata impenna e lascia il
riquadro. Cercare il voto più alto su tutto l'asse porta allo sterzo tutto a
destra, con una promessa di $+30{,}1$ a fronte di un valore vero di $-0{,}49$;
cercarlo dentro la fascia porta a $-0{,}21$, dove promessa e valore coincidono.
```

Il meccanismo è semplice, e la {numref}`fig-supporto-dei-dati` mostra dove
agisce. Dentro il tratto coperto dai quaranta punti la curva stimata li segue
fedelmente; fuori da quel tratto non ha più nessun dato che la vincoli, e
basta una piccola pendenza sbagliata al bordo perché impenni verso l'alto. [La
flessibilità del modello decide quanto è forte l'impennata, non se ci
sarà]{.pt-matita}. Ad esempio, ripetendo lo stesso calcolo con una retta al
posto della curva, il voto più alto cade di nuovo sullo sterzo tutto a destra,
con una promessa di $+2{,}06$ dove il voto migliore possibile vale zero.
L'errore si eviterebbe soltanto scegliendo la forma giusta, che qui è la
parabola; ma la forma giusta non è nota, perché è ciò che si sta cercando.

Si può invece limitare la ricerca alla zona coperta dai dati, che prende il
nome di **supporto**: qui è il tratto compreso fra il più piccolo e il più
grande dei quaranta punti. Dentro il supporto si sceglie $-0{,}21$, e la stima
($-0{,}25$) torna a coincidere con il valore vero ($-0{,}26$). Questo vincolo
è, in miniatura, la prima famiglia di soluzioni, e ne mostra anche il limite:
l'azione perfetta, $+0{,}3$, resta irraggiungibile, perché nell'archivio non
c'è. Si rinuncia all'azione migliore
per non farsi ingannare da stime sbagliate, e l'RL offline accetta
continuamente questo compromesso.

## BCQ: restare vicini a ciò che è stato visto

L'esempio suggerisce un'idea semplice: se il problema nasce dal voto
attribuito ad azioni mai provate, [conviene escluderle, cioè cercare il voto
più alto soltanto fra le azioni che compaiono nell'archivio]{.pt-matita}.

Questa idea, applicata al controllo continuo con reti profonde e dati fissi, è
alla base di **BCQ** (*Batch-Constrained deep Q-learning*), proposto nel 2019
da Scott Fujimoto, David Meger e Doina Precup {cite}`fujimoto2019off`; gli
autori stessi lo presentano come il primo algoritmo di questo tipo.

`````{tab} Elementare

Per sapere quali ricette siano plausibili, BCQ impara a imitare chi ha
raccolto i dati. Da una parte addestra una rete a rispondere alla domanda «in
una serata come questa, che cosa avrebbe cucinato la nonna?»: questa rete
propone alcune ricette possibili, tutte simili a quelle che compaiono nei
quaderni. Dall'altra parte la rete dei voti giudica solo le ricette
proposte, e BCQ sceglie la migliore.

Così la rete dei voti giudica soltanto ricette vicine a quelle dei quaderni:
un piatto lontano da tutto ciò che è scritto non riceve mai un voto, e quindi
non può vincere la scelta con un voto inventato.

Questo significa che BCQ può solo ripetere ciò che faceva la nonna? No,
per due motivi. Il primo è che fra le ricette plausibili BCQ può scegliere la
*migliore*, mentre la nonna a volte sbagliava, e già questo basta a fare
meglio di lei. Il secondo è che ogni ricetta proposta può essere ritoccata un
poco. Una rete impara quanto ritoccarla, ma il ritocco massimo consentito è un
numero che si sceglie a mano prima di cominciare: alzandolo o abbassandolo,
BCQ si sposta fra il copiare la nonna e il fidarsi dei voti. Il ritocco
comporta un rischio, ma un rischio controllato, perché si resta vicini a un
piatto che è stato davvero cucinato, senza inventarne uno dal nulla.

`````

`````{tab} Superiore

Per sapere quali azioni siano plausibili, BCQ addestra un modello generativo
sulle coppie $(s, a)$ del dataset: dato uno stato, il modello genera azioni
simili a quelle che $\pi_\beta$ avrebbe scelto in situazioni analoghe. Il
modello è un *variational autoencoder*, un'architettura che comprime i dati in
poche variabili latenti e da quelle li ricostruisce, derivata nella
{doc}`sezione sul salto probabilistico
</ModelliLatenti/il-salto-probabilistico>`. BCQ massimizza poi la funzione $Q$
solo su un piccolo insieme di azioni campionate da questo generatore,
ciascuna corretta da una piccola perturbazione appresa che lascia un margine
di miglioramento:

$$
\pi(s) = \operatorname*{arg\,max}_{a_i + \xi_\phi(s, a_i, \Phi)}
Q_\theta\big(s,\, a_i + \xi_\phi(s, a_i, \Phi)\big),
\qquad a_i \sim G_\omega(s),\quad i = 1, \dots, n,
$$

dove $G_\omega$ è il generatore, $\xi_\phi$ è la perturbazione, la cui
ampiezza non può superare $\Phi$, e $n$ è il numero di azioni candidate (nel
lavoro originale $n = 10$). I due parametri collocano BCQ fra due estremi: con
$\Phi = 0$ e $n = 1$ si ricade nella clonazione comportamentale, mentre con
$\Phi$ pari all'intera ampiezza delle azioni e $n \to \infty$ si torna al
Q-learning su tutto lo spazio.

Lo stesso meccanismo dei candidati serve a costruire il bersaglio, e in questo
modo si interrompe la propagazione dell'errore. Siano $a'_i \sim G_\omega(s')$
le azioni candidate nello stato successivo, $\tilde a_i = a'_i + \xi_\phi(s',
a'_i, \Phi)$ le azioni perturbate, e $Q_{\theta_1}$, $Q_{\theta_2}$ due reti,
con le rispettive copie ritardate $\theta'_j$. Il bersaglio è

$$
y = r + \gamma \max_{i}\Big[\lambda \min_{j=1,2} Q_{\theta'_j}(s', \tilde a_i)
+ (1-\lambda)\max_{j=1,2} Q_{\theta'_j}(s', \tilde a_i)\Big],
$$

dove $\lambda$ regola il peso dato all'incertezza sui passi futuri (nel lavoro
originale $\lambda = 0{,}75$; con $\lambda = 1$ si ottiene il *clipped double
Q-learning*). L'operatore di massimizzazione non può più cadere nelle regioni
OOD, perché sceglie la migliore *fra le azioni che si sarebbero davvero potute
compiere*.

`````

BCQ risponde allo spostamento di distribuzione nel modo più diretto: costruisce
un recinto attorno ai dati e non ne esce.

## CQL: essere pessimisti sull'ignoto

Per costruire il suo recinto, BCQ ha bisogno di una seconda rete, quella che
imita chi ha raccolto i dati. Nel 2020 Aviral Kumar, Aurick Zhou, George
Tucker e Sergey Levine mostrano che si può ottenere lo stesso effetto senza
questa seconda rete, con **CQL** (*Conservative Q-Learning*)
{cite}`kumar2020conservative`. Invece di vietare le azioni mai viste, cioè le
azioni fuori distribuzione (OOD), CQL [le rende *poco appetibili*, intervenendo
direttamente sulla *loss* dell'addestramento]{.pt-matita}.

`````{tab} Elementare

Un critico gastronomico prudente segue una regola: per i piatti documentati
nei quaderni si fida di ciò che c'è scritto, mentre per quelli che non ha mai
assaggiato presume il peggio. Il suo pessimismo non è uguale per tutti:
colpisce soprattutto i piatti mai provati che sulla carta sembrano più
promettenti, perché sono quelli che rischiano di rovinargli la serata.

CQL insegna questa prudenza alla rete dei voti. Una rete non impara tutto in
una volta, ma si corregge migliaia di volte, di poco ogni volta, e a ogni
correzione CQL aggiunge due spinte: abbassa i voti delle ricette che nel
diario non compaiono e alza quelli delle ricette che vi sono scritte. Il
risultato è un sistema di voti *conservativo*, cioè pessimista su tutto ciò
che non ha visto.

La forza di queste spinte si regola a mano, con un numero che in gergo si
chiama iperparametro. Se il numero è piccolo, la prudenza resta una semplice
inclinazione: un piatto mai assaggiato che il critico immagina strepitoso può
ancora finire in cima alla lista. Se è grande, tutto ciò che non è
documentato sprofonda, e il critico non esce più dai quaderni, nemmeno quando
fuori ci sarebbe di meglio.

Ciò che si riesce a dimostrare, inoltre, è più debole di quanto la regola
lasci pensare. Prendi una serata e i piatti che il critico ordinerebbe: la
media dei voti che lui dà a quei piatti non supera quanto la serata varrà
davvero, se si ordina come dice lui. Un singolo piatto del gruppo può ancora
essere sopravvalutato, e può ancora battere un piatto documentato. La garanzia
riguarda la media, non ogni riga della lista, e vale per una serata simile a
quelle che i quaderni raccontano: per una serata che nei quaderni non c'è non
è promesso niente.

La garanzia vale a due condizioni. La prima è che le spinte siano abbastanza
forti, e quanto debbano esserlo dipende da quanto ciascun piatto è
documentato: un piatto cucinato una volta sola ha un voto incerto, e richiede
una spinta verso il basso più forte di un piatto cucinato cento volte. La
seconda condizione riguarda il modo in cui il critico raggruppa i piatti che
si somigliano. Finché ogni piatto ha la sua scheda, oppure il critico ha
deciso le somiglianze una volta per tutte («i risotti con i risotti, le zuppe
con le zuppe»), quanto la spinta su un piatto immaginato tocca gli altri è
noto in anticipo, e la garanzia regge.

Un critico vero, però, impara strada facendo che cosa somiglia a che cosa. In
questo caso la spinta che abbassa un piatto immaginato si trasmette ai piatti
simili, compresi quelli scritti nei quaderni, in una misura che cambia mentre
lui impara: la prudenza continua a funzionare in pratica, ma la garanzia
teorica viene meno.

`````

`````{tab} Superiore

CQL aggiunge alla consueta minimizzazione dell'errore di Bellman un termine di
regolarizzazione che abbassa i valori delle azioni fuori distribuzione:

$$
\min_{Q}\ \alpha\Big(
\underbrace{\mathbb{E}_{s\sim\mathcal{D},\, a\sim\mu(\cdot\mid
s)}\big[Q(s,a)\big]}_{\text{abbassa: azioni OOD}}
-
\underbrace{\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[Q(s,a)\big]}_{\text{alza:
azioni nel dataset}}
\Big)
+ \tfrac{1}{2}\,\mathbb{E}_{\mathcal{D}}\Big[\big(Q - \hat{\mathcal{B}}Q\big)^2\Big].
$$

Qui $\mu(\cdot\mid s)$ è una distribuzione *ampia* di azioni candidate (in
pratica una softmax sui $Q$ stessi, oppure la distribuzione uniforme),
$\hat{\mathcal{B}}Q$ è il target di Bellman calcolato sull'iterata precedente
e $\alpha>0$ regola il grado di conservatività. Il primo termine abbassa i
valori $Q$ delle azioni campionate da $\mu$, tipicamente OOD, mentre il
secondo li alza sulle azioni realmente presenti in $\mathcal{D}$.

Kumar e colleghi dimostrano che, per $\alpha$ abbastanza grande e con $\mu$
uguale alla policy che si sta valutando, il valore atteso delle azioni sotto
la $Q$ così ottenuta è minore o uguale al vero valore della policy in ogni
stato del dataset. Si tratta di un limite inferiore *in valore*, non punto per
punto: la singola stima $Q(s,a)$ può ancora superare quella vera, e per gli
stati mai visti il limite non è garantito affatto.

La garanzia ha inoltre limiti di validità precisi. L'enunciato principale
riguarda il caso tabellare, e vale per un $\alpha$ abbastanza grande rispetto
all'errore di campionamento, che dipende da quante volte la coppia $(s,a)$
compare nel dataset. In appendice gli autori estendono il risultato agli
approssimatori lineari e alle reti nel regime del *neural tangent kernel*, in
cui le caratteristiche interne della rete restano di fatto congelate; una
rete addestrata normalmente non soddisfa nessuna delle due ipotesi. L'analisi
di CQL con reti profonde reali è lasciata a lavori futuri, e nella pratica il
metodo funziona come un'euristica efficace, motivata dal risultato teorico nei
casi ideali.

`````

## IQL: non guardare mai fuori dai dati

CQL valuta ancora le azioni OOD, anche se poi le penalizza. Nel 2022 Ilya
Kostrikov, Ashvin Nair e Sergey Levine propongono **IQL** (*Implicit
Q-Learning*) {cite}`kostrikov2022offline`, il cui scopo è costruire una
strategia migliore di quella che ha raccolto i dati *senza mai chiedere alla
rete dei voti quale voto darebbe a un'azione che nell'archivio non c'è*. [Un
metodo che non guarda mai fuori dai dati non può essere ingannato da ciò che
sta fuori]{.pt-matita}.

Il nome indica che il miglioramento della policy avviene in modo implicito.
Nel Q-learning il valore di una situazione è il voto dell'azione migliore fra
tutte quelle possibili, ed è attraverso questo massimo che entrano in gioco
le azioni mai provate. IQL non calcola mai quel massimo:
ottiene il valore per un'altra strada, come sottoprodotto di una stima
condotta sui soli dati, e l'azione mai provata non viene nemmeno nominata.

`````{tab} Elementare

Come si può scegliere bene senza considerare i piatti che nessuno ha cucinato?
IQL cambia la domanda che rivolge ai quaderni. Non chiede più «quanto
varrebbe questa ricetta ipotetica?», che è la domanda da cui nascono i voti
inventati, ma «nelle serate come questa, quanto sono riuscite le ricette
provate, contando di più quelle andate meglio?». La risposta a questa domanda
è il metro della situazione. È come giudicare le possibilità di una cucina dai
suoi piatti più riusciti, senza fantasticare su menù mai esistiti.

Il voto di una ricetta e il metro di una situazione si calcolano l'uno
dall'altro: il voto tiene conto del metro della situazione in cui la ricetta
ti porta, e il metro si ricava dai voti delle ricette provate in quella
situazione. Se si aggiornano entrambi nello stesso istante, i due calcoli si
inseguono senza mai fermarsi. Per evitarlo si tiene sul tavolo una copia dei
voti stampata poco prima, come la rete-target di DQN, e si ricalcola il metro
leggendo quella copia, che resta ferma e fa da appoggio.

Con quel metro («quanto si ottiene qui scegliendo bene fra ciò che è stato
fatto») si rileggono infine le pagine del diario: le ricette che nella loro
situazione sono riuscite meglio del solito vengono imitate di più, le altre di
meno. Nessuna azione fuori dal diario viene mai nominata: dove gli altri
metodi mettono recinti o penalità, IQL elimina l'occasione stessa di
sbagliare.

`````

`````{tab} Superiore

L'idea consiste nel sostituire il $\max_{a'} Q(s',a')$, che costringe a
spaziare su tutte le azioni, con una funzione valore $V(s')$ stimata per
**regressione expectile**. Con un livello di expectile $\tau$ alto, vicino a
$1$, $V(s)$ approssima il *massimo* dei valori $Q(s,a)$, ma solo sulle azioni
$a$ *effettivamente osservate* in quello stato: coglie il valore delle azioni
migliori fra quelle compiute, senza mai nominare un'azione ipotetica. Con i
valori di $\tau$ usati in pratica la stima sta fra la media e il massimo,
tanto più vicina al massimo quanto più $\tau$ si avvicina a $1$. Le reti del
valore si addestrano per pura regressione sui dati:

$$
\mathcal{L}_V = \mathbb{E}_{(s,a)\sim\mathcal{D}}\Big[ L_2^{\tau}\big(Q(s,a) -
V(s)\big)\Big],
\qquad
L_2^{\tau}(u) = \big|\,\tau - \mathbb{1}(u<0)\,\big|\; u^2,
$$

$$
\mathcal{L}_Q = \mathbb{E}_{(s,a,s')\sim\mathcal{D}}\Big[\big(r + \gamma\,
V(s') - Q(s,a)\big)^2\Big].
$$

Qui $\tau \in (0,1)$ è l’expectile, in pratica $\tau \approx 0{,}7$–$0{,}9$.
Questo $\tau$ è il livello dell'asimmetria, e non ha niente a che vedere né
con la traiettoria né con il peso dello scorrimento di DDPG. La perdita
asimmetrica $L_2^\tau$ pesa di più i residui positivi, e spinge così $V$ verso
la parte alta della distribuzione dei $Q$ nel dataset. Il $Q$ dentro
$\mathcal{L}_V$ è una copia ritardata, come la rete-target di DQN: senza
questa copia le due regressioni si inseguirebbero a vicenda, e nessuna delle
due avrebbe un riferimento fermo. Il target di $\mathcal{L}_Q$ usa $V(s')$, e
non un massimo su azioni arbitrarie: per questo nessuna azione OOD viene mai
valutata.

La policy si estrae infine per *advantage-weighted regression*, imitando le
azioni del dataset con peso
$\exp\!\big(\beta_{\text{AWR}}\,(Q(s,a)-V(s))\big)$. L'esponenziale mantiene
positivi i pesi anche quando il vantaggio è negativo. Il parametro
$\beta_{\text{AWR}}$ è l'inverso di una temperatura (con la policy
comportamentale $\pi_\beta$ ha in comune solo la lettera) e decide se la
policy somiglia di più a quella che ha raccolto i dati
($\beta_{\text{AWR}} \to 0$) o a quella che insegue il vantaggio massimo
($\beta_{\text{AWR}}$ grande). Nell'implementazione degli autori i pesi sono
troncati a $100$, perché l'esponenziale non faccia esplodere il peso di un
singolo campione.

`````

Il nucleo di IQL si scrive in PyTorch in poche righe, ed è una misura d'errore
volutamente asimmetrica: con `tau=0.8` la perdita penalizza una stima per
difetto quattro volte più di una stima per eccesso ($0{,}8$ contro $0{,}2$).
Poiché l'errore per difetto pesa di più, il valore stimato si colloca sopra la
media dei voti osservati, ma senza raggiungere il voto più alto. Ad esempio,
con voti distribuiti uniformemente fra $0$ e $1$ la stima si ferma a
$0{,}667$, e si avvicina al massimo solo quando $\tau$ tende a $1$.

```python
import torch

def expectile_loss(q, v, tau=0.8):
    # regressione expectile: residui positivi pesati di piu (tau > 0.5).
    # detach(): q e' la copia ferma, l'aggiornamento tocca solo v.
    diff = q.detach() - v
    peso = torch.where(diff > 0, tau, 1.0 - tau)
    return (peso * diff.pow(2)).mean()

# dove si posa la stima: si provano i candidati e si tiene il piu' economico
voti = torch.linspace(0, 1, 10_001, dtype=torch.float64)   # uniformi fra 0 e 1
candidati = torch.linspace(0, 1, 1_001, dtype=torch.float64)
for tau in (0.5, 0.8, 0.9, 0.99):
    perdite = torch.stack([expectile_loss(voti, v, tau) for v in candidati])
    migliore = candidati[perdite.argmin()]
    print(f"tau={tau:4.2f}: la stima si posa a {migliore:.3f}")
```

```text
tau=0.50: la stima si posa a 0.500
tau=0.80: la stima si posa a 0.667
tau=0.90: la stima si posa a 0.750
tau=0.99: la stima si posa a 0.909
```

## Decision Transformer: l'RL come previsione di sequenze

BCQ, CQL e IQL adattano il Q-learning perché funzioni con dati fissi. Nel 2021
un gruppo di Berkeley, Facebook AI Research e Google Brain (Lili Chen, Kevin
Lu e colleghi) propone di cambiare prospettiva
{cite}`chen2021decision`: trattare l'apprendimento offline come un problema di
modellazione di sequenze, lo stesso compito in cui eccellono i Transformer
alla base dei modelli linguistici.

`````{tab} Elementare

Un modello linguistico impara a completare le frasi: dopo aver letto miliardi
di testi, se gli dài l'inizio di una frase predice la parola successiva. Il
**Decision Transformer** fa lo stesso, ma la sua «frase» è una partita, cioè
una sequenza di situazioni e di mosse. Lo alleni sui diari delle partite
passate a completare la sequenza, rispondendo alla domanda «dopo questa
situazione, quale mossa è stata fatta?».

Prima di ogni mossa, inoltre, gli si dice *quanto punteggio si vuole ancora
totalizzare da quel momento alla fine*. In addestramento questo numero è noto,
perché basta sommare le ricompense future. Al momento di giocare gli si dà un
obiettivo ambizioso («da qui voglio fare cento punti»), e il modello, sulla
base di tutte le partite che ha visto, produce le mosse che *di solito portano
a cento punti*. Il traguardo si aggiorna a ogni mossa: dopo aver ottenuto venti
punti, la richiesta per il resto della partita diventa ottanta. Il modello non
calcola alcun valore: si limita a recitare la partita che gli hai chiesto.

Al Decision Transformer manca la capacità di rimediare. Se una mossa
sbagliata lo porta in una posizione che nei diari non compare, il modello
produce comunque una mossa, ma risponde a una domanda che non ha mai visto; e
poiché la posizione successiva dipende da quella risposta, la distanza dalle
partite dei diari si allarga a ogni passo invece di ridursi.

`````

`````{tab} Superiore

Il Decision Transformer riordina la traiettoria come una sequenza di token

$$
\big(\hat{R}_1,\, s_1,\, a_1,\ \hat{R}_2,\, s_2,\, a_2,\ \dots,\ \hat{R}_T,\,
s_T,\, a_T\big),
\qquad
\hat{R}_t = \sum_{t'=t}^{T} r_{t'},
$$

dove $\hat{R}_t$ è il **return-to-go**, cioè la somma delle ricompense da $t$
in poi. Un Transformer causale in stile GPT (la stessa architettura ad
auto-attenzione mascherata descritta nel {doc}`capitolo sui Transformer
</Transformers/overview>`) predice in modo autoregressivo l'azione $a_t$,
condizionando sui token precedenti: il ritorno desiderato, gli stati e le
azioni fino a $s_t$. L'addestramento è puramente supervisionato, e minimizza
l'errore fra l'azione predetta e quella del dataset (la cross-entropy per
azioni discrete, l'MSE per azioni continue). Si tratta di clonazione
comportamentale, cioè di imitazione delle azioni osservate, con in più il
condizionamento sul ritorno desiderato.

Non compaiono né l'equazione di Bellman, né il bootstrapping, né l'operatore
$\max$, e quindi manca anche la sovrastima delle azioni OOD che affligge il
Q-learning offline. D'altra parte il metodo eredita la fragilità della
clonazione: la distribuzione degli stati resta quella di chi ha prodotto il
dataset, non quella indotta dalla policy appresa.

Durante l'esecuzione si fissa il return-to-go iniziale desiderato
$\hat{R}_1$, si osserva lo stato e si genera l'azione; a ogni passo si
sottrae dal return-to-go la ricompensa ottenuta, e si prosegue. Il metodo
collega esplicitamente il reinforcement learning e la modellazione di
sequenze (*sequence modeling*): si condiziona sul risultato voluto, anziché
inseguire un valore stimato. Un confronto successivo suggerisce che il
condizionamento conti più dell'architettura: sui compiti di locomozione
simulata una semplice rete densa condizionata sul ritorno eguaglia il Decision
Transformer {cite}`emmons2022rvs`.

`````

Il Decision Transformer non è sempre il metodo migliore, e il caso in cui
perde è facile da capire. Poiché riproduce per lo più partite che ha visto, se
nell'archivio non c'è nemmeno una partita andata a finire bene ha ben poco da
recitare. Al modello si può chiedere anche un ritorno più alto del massimo
presente nell'archivio, ma secondo gli autori la richiesta viene soddisfatta
soltanto in alcuni giochi {cite}`chen2021decision`.

CQL e IQL, invece, stimano i voti, e questo dà loro una capacità in più: sanno
«ricucire» le partite (*stitching*). Un voto è legato a una singola mossa in
una singola situazione, non a una partita intera. Se due partite mediocri
passano entrambe per la stessa situazione, quindi, l'inizio buono della prima
si può unire al finale buono della seconda, e ne risulta un percorso migliore
di entrambe, che nell'archivio non c'è. Il Decision Transformer, che racconta
le partite per intero, non ha un meccanismo per questa ricucitura. Gli autori
la riscontrano tuttavia su un piccolo problema di percorsi in un grafo, dove il
15,8% dei percorsi generati non compare in nessuna partita dell'archivio
{cite}`chen2021decision`; ma lì è un effetto osservato, mentre nei metodi
basati sui valori la ricucitura discende dalla forma stessa del voto.

Insieme al Trajectory Transformer di Janner e colleghi, uscito il giorno dopo
{cite}`janner2021offline`, il Decision Transformer ha comunque aperto una
linea di ricerca feconda, secondo cui [una parte del reinforcement learning si
può riformulare come apprendimento supervisionato di sequenze, condizionato
sul risultato che si vuole]{.pt-matita}.

## Un filo che torna: le preferenze dell'RLHF

Un filo collega l'RL offline all’RLHF, già introdotto nella
{doc}`sezione sulla ricerca ad albero <mcts-alphago>`: è il metodo con cui si
addestrano gli assistenti conversazionali {cite}`ouyang2022training`.
Alcune persone confrontano a due a due le risposte del modello e indicano
quale preferiscono; da quei confronti si costruisce un giudice automatico, il
*modello di ricompensa*, che da quel momento assegna i voti al posto loro.

Quei confronti formano un archivio, che resta fermo mentre l'addestramento
procede. Ouyang e colleghi scrivono però che i due passi, cioè raccogliere
confronti e ottimizzare il modello, si possono ripetere di continuo, tornando
dalle persone a chiedere nuovi giudizi sulle risposte della versione migliore
del momento. I confronti si raccolgono quindi a tornate: fra una tornata e
l'altra il giudice resta identico, mentre la maggior parte dei confronti su
cui è stato costruito riguarda risposte di versioni precedenti.

Questo basta perché l'RLHF erediti le difficoltà dell'apprendimento offline.
Durante l'ottimizzazione il modello si allontana dalle risposte che le persone
hanno giudicato, e dove nessuno ha giudicato niente il giudice automatico è
più facile da ingannare: si ripresenta il problema delle azioni fuori dai
dati. Anche il rimedio appartiene alla stessa famiglia: al punteggio che il
modello cerca di aumentare si sottrae una penalità che cresce con la distanza
dalle risposte di partenza, in modo che allontanarsi resti possibile ma sempre
meno conveniente.

Questa dinamica spiega anche *perché* si ripetono le tornate. [Mentre viene
ottimizzato, il modello si sposta fuori dalla zona coperta dai vecchi
confronti, e quei confronti valgono sempre meno]{.pt-matita}; tornare dalle
persone serve a farsi giudicare le risposte attuali, e non quelle di prima.
Che si tratti di terapia intensiva o di assistenti conversazionali, imparare
da dati fissi pone sempre la stessa domanda: quanto possiamo fidarci di ciò
che non abbiamo mai visto?

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- L'RL offline impara da un archivio chiuso di esperienze già accadute, come
  i quaderni di ricette della nonna: qualcun altro ha agito e ha lasciato
  scritto com'è andata. L'agente non può assaggiare piatti nuovi né fare prove
  sul campo.
- Il Q-learning classico, applicato così com'è, può fallire gravemente, anche
  se con archivi enormi e vari a volte funziona. L'agente cerca sempre il voto
  più alto, e i voti più alti tendono a cadere sulle azioni mai provate,
  quelle su cui il modello può solo tirare a indovinare (il risotto al
  peperoncino da dieci e lode). Nessuna prova può smentire quel voto gonfiato,
  che anzi contagia le stime vicine.
- BCQ costruisce un recinto: valuta solo le azioni plausibili secondo
  l'archivio, generate imitando chi ha raccolto i dati. CQL non vieta nulla, ma
  insegna la prudenza: abbassa i voti di ciò che non è mai stato provato e
  alza quelli di ciò che è documentato. La garanzia che se ne ricava riguarda
  la media dei voti delle azioni che l'agente sceglierà, non ogni singolo voto:
  un voto gonfiato può ancora sfuggire, e nelle situazioni che l'archivio non
  contiene non è promesso niente. IQL elimina l'occasione stessa di sbagliare:
  chiede solo quanto hanno ottenuto, in situazioni come questa, le azioni
  migliori fra quelle compiute, e non nomina mai un'azione fuori dal diario.
- Il Decision Transformer cambia domanda: tratta la partita come una frase da
  completare, e si allena sui diari a predire la mossa successiva. Gli si dice
  anche quanto punteggio si vuole ancora totalizzare, e il modello produce le
  mosse che di solito portano a quel punteggio. Non deve stimare nessun voto,
  e quindi non ci sono voti gonfiati, ma non sa rimediare quando finisce in
  una posizione che i diari non contengono.
- Anche i confronti con cui le persone giudicano le risposte di un assistente
  conversazionale formano un archivio, che si riapre a tornate ma resta fermo
  mentre l'addestramento procede. Il giudice costruito su quei confronti si
  inganna più facilmente dove nessuno ha giudicato niente, e il rimedio è della
  stessa famiglia: una penalità che tiene il modello vicino a com'era
  all'inizio.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L'RL offline (batch RL) impara da un dataset fisso di transizioni
  $\mathcal{D}=\{(s,a,r,s')\}$, raccolto da una policy comportamentale
  $\pi_\beta$, senza alcuna nuova interazione con l'ambiente.
- Il Q-learning off-policy ingenuo può fallire per lo spostamento di
  distribuzione: l'operatore $\max$ sovrastima le azioni fuori distribuzione
  (errore di estrapolazione), la policy le insegue e, poiché nessuna prova
  smaschera l'errore, la sovrastima si propaga {cite}`fujimoto2019off`.
- BCQ limita le azioni valutate a quelle plausibili secondo un modello
  generativo del dataset. CQL aggiunge un termine conservativo che abbassa i
  $Q$ delle azioni OOD e alza quelli delle azioni del dataset, e ottiene così
  un limite inferiore del valore negli stati del dataset, non punto per punto
  {cite}`kumar2020conservative`. IQL stima $V$ per regressione expectile e non
  interroga mai azioni fuori dai dati {cite}`kostrikov2022offline`.
- Il Decision Transformer riformula l'RL come modellazione di sequenze:
  condiziona sul *return-to-go* desiderato e predice l'azione con un
  Transformer, con un addestramento puramente supervisionato
  {cite}`chen2021decision`.
- Anche i dati di preferenza dell’RLHF formano un dataset, raccolto a tornate
  e fermo fra una tornata e l'altra: il modello di ricompensa viene
  interrogato fuori dal suo supporto e si lascia sfruttare
  {cite}`gao2023scaling`, e la penalità KL verso il modello di partenza è un
  rimedio della stessa famiglia {cite}`ouyang2022training`.
```
`````
