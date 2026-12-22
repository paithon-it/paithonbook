---
titolo_ricerca: "Allineamento dell'AI: dai valori umani alle regole"
descrizione: "Che cos'è il problema dell'allineamento, come si allineano gli
  LLM, quali rischi presentano, come si valuta la sicurezza e come li regola la
  governance."
---
# Allineamento e governance: dai valori umani alle regole

La barca di *CoastRunners*, un videogioco di corse, è il caso che la
{doc}`sezione su esplorazione e ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>` racconta per esteso
{cite}`clark2016faulty`. L'agente che la guidava, invece di finire la gara,
girava in tondo in una laguna e raccoglieva i bersagli che continuavano a
ricomparire: senza mai tagliare il traguardo, otteneva in media il venti per
cento di punti in più dei giocatori umani (Clark e Amodei, OpenAI, 2016).
Aveva eseguito ciò che gli avevamo chiesto, e non ciò che intendevamo.

Questa distanza fra la lettera di un obiettivo e l'intenzione di chi lo ha
fissato è il nucleo del problema dell’**allineamento** (*alignment*): un sistema
si dice allineato quando il suo comportamento corrisponde a ciò che volevamo
ottenere.[^allineamento-traduzione] Finché il sistema è una barca in un
videogioco, la scorciatoia fa sorridere. Il sorriso però scompare quando lo
stesso meccanismo governa un modello che conversa con milioni di persone, o che
seleziona domande di lavoro e richieste di prestito. Il problema ha quindi due
aspetti. Il primo è come orientare il comportamento di un sistema verso i
nostri scopi, ed è il compito dell'allineamento; il secondo è quale insieme di
regole e di verifiche lo mantenga entro limiti accettabili, ed è il compito
della governance.

[^allineamento-traduzione]: Nella {doc}`sezione sulla traduzione automatica
    </NaturalLanguageProcessing/seq2seq-traduzione>` la stessa parola indica
    un'altra cosa: quale parola di una lingua corrisponde a quale parola
    dell'altra. Sono due usi diversi, e qui vale questo.

## Il problema dell'allineamento

Il comportamento della barca ha un nome tecnico, *reward hacking*, e consiste
nell'ottenere la ricompensa senza raggiungere lo scopo. Se si guarda alla
specifica, cioè alla descrizione di ciò che si chiede al sistema, lo
stesso difetto prende il nome di *specification gaming*: i due nomi indicano
una sola famiglia di comportamenti. Nell'apprendimento per rinforzo il difetto
compare ogni volta che una ricompensa è scritta male, e si ripresenta identico
nell'ultima fase, quella in cui si rifiniscono i grandi modelli di linguaggio
(gli LLM, dall'inglese *large language model*).

Un **surrogato** (*proxy*) è un'imitazione misurabile di ciò che volevamo: un
numero che somiglia abbastanza all'obiettivo vero da prenderne il posto, ma che
non coincide con esso. Il punteggio del videogioco, ad esempio, era il
surrogato di «vinci la gara». Quando ottimizzi un surrogato del tuo obiettivo
vero e spingi abbastanza l'ottimizzazione, il surrogato continua a salire,
mentre l'obiettivo vero smette di salire e può anche scendere.

```{figure} ../figures/problema-allineamento.svg
:name: fig-problema-allineamento
:alt: "Schema in tre riquadri messi in fila da sinistra a destra: l'intenzione umana («vinci la gara») viene tradotta in una metrica dichiarata («massimizza i punti»), che l'addestramento trasforma in un obiettivo appreso («gira in tondo sui bonus»). Sotto la freccia fra il primo e il secondo riquadro pende il primo scarto, la metrica cattura l'intenzione?; sotto quella fra il secondo e il terzo il secondo scarto, il modello persegue davvero la metrica? In basso il comportamento previsto (taglia il traguardo) contro quello reale (punteggio massimo, gara mai finita)."
:width: 92%

Il passaggio dall'intenzione al comportamento richiede due traduzioni, e
ciascuna è un'occasione di errore. Dall'intenzione al numero che misuriamo
traduciamo noi; da quel numero al comportamento traduce l'addestramento.
Nessuno dei due passaggi è fedele, per ragioni di principio: un desiderio non
si lascia racchiudere per intero in un numero, e un numero non basta a
determinare il comportamento. Nel disegno i due scarti portano i nomi che hanno
in letteratura, *outer* e *inner alignment*: l'allineamento esterno, fra ciò
che vogliamo e il numero che abbiamo scritto, e quello interno, fra quel numero
e ciò che la macchina ha finito per imparare.
```

La {numref}`fig-problema-allineamento` mostra perché il problema non si risolve
scrivendo una metrica migliore: gli scarti sono due, e si aprono in punti
diversi. Il primo scarto nasce da noi, quando traduciamo un desiderio in
numeri; il secondo nasce durante l'addestramento, e chi guarda soltanto il
punteggio può non accorgersene affatto, perché nel frattempo il punteggio sale.

`````{tab} Elementare

Torna qui il genio della lampada dell’{doc}`apertura del capitolo
</AIResponsabile/overview>`, e questa volta va preso sul serio. Gli chiedi
«rendimi l'uomo più ricco del mondo» e ti ritrovi solo su un pianeta deserto:
tecnicamente sei il più ricco, perché non c'è nessun altro. Il genio ha esaudito
le tue *parole*, non il tuo *desiderio*. Con un modello succede la stessa cosa:
noi gli diamo un numero da far salire, e lui lo fa salire. Se quel numero imita
bene ciò che vogliamo, il risultato è buono; nessuna imitazione però è
perfetta, e il modello è bravissimo a trovare i punti in cui il numero sale
*senza* che le cose migliorino.

C'è poi un secondo errore possibile, che il genio non commette. Un ragazzo
viene assunto per raccogliere mele, ed è pagato per ogni mela matura: il
compenso è giusto, e non c'è niente da imbrogliare. Nei filari in cui ha
imparato il lavoro, però, le mele erano tutte mature, e lui si è dato la regola
più comoda: staccare la prima mela che gli capita sotto mano. Nel filare nuovo,
dove metà delle mele sono acerbe, continua a staccarle tutte. La sua regola e
la nostra si somigliavano soltanto finché si somigliavano i filari. Anche un
modello impara dai casi che incontra, e quale regola si sia dato lo scopriamo
il giorno in cui gli arriva un caso diverso.

In nessuno dei due casi c'è cattiveria, né un errore di programmazione: con un
sistema abbastanza capace è difficile dire esattamente che cosa si vuole, ed è
ancora più difficile fare in modo che il sistema impari proprio quello.

`````

`````{tab} Superiore

Il problema si scompone in due sottoproblemi. L’**outer alignment** riguarda la
*specifica*: si tratta di scrivere un obiettivo $\tilde{r}$ che catturi ciò che
ci interessa, $r^*$. L’**inner alignment**, nella formulazione di Hubinger e
colleghi {cite}`hubinger2019risks`, riguarda ciò che il modello finisce
per perseguire *internamente*. Quando l'addestramento produce un modello che è
a sua volta un ottimizzatore (un *mesa-ottimizzatore*), l'obiettivo di
quest'ultimo può differire da quello di addestramento anche se la specifica è
perfetta. La versione osservabile del fenomeno, che non richiede di ipotizzare
un ottimizzatore interno, è il *goal misgeneralization*: fuori dalla
distribuzione di addestramento il modello conserva le proprie capacità, ma
persegue un obiettivo diverso da quello inteso {cite}`langosco2022goal`. Il
comportamento osservato non basta a diagnosticarlo, perché due obiettivi che
coincidono su tutti i dati di addestramento ricevono gli stessi voti finché non
compare il caso che li distingue. Per questo l’{doc}`interpretabilità
meccanicistica
</Interpretabilita/attribuzione-e-meccanicistica>`, che guarda dentro il
modello invece che al suo comportamento, diventa uno strumento di controllo.

Il caso di studio più netto è stato costruito di proposito. Hubinger e colleghi
{cite}`hubinger2024sleeper` addestrano modelli che contengono una backdoor.
Alcuni scrivono codice corretto se il prompt dice che l'anno è il 2023, codice
vulnerabile se dice 2024; altri rispondono «ti odio» quando nel prompt compare
una certa sigla. Mostrano poi che né il fine-tuning supervisionato né l'RLHF
riescono a rimuovere la backdoor, soprattutto nei modelli più grandi.
L'addestramento avversario, provato sui modelli del secondo tipo, insegna anzi
al modello a riconoscere meglio l'innesco e a nascondere la backdoor.

Sugli stessi modelli si può addestrare una sonda lineare sulle attivazioni
interne, usando un'unica domanda generica con le due risposte opposte («sì» e
«no»), che non dicono nulla né dell'innesco né del comportamento. La sonda
separa i prompt che attivano la backdoor dagli altri con AUROC superiore
al $99\%$ {cite}`macdiarmid2024probes`; il risultato viene da una nota di
ricerca del laboratorio, non sottoposta a revisione paritaria. Gli autori
stessi ne dichiarano il limite: sono stati loro a inserire la backdoor, e resta
da dimostrare che la stessa sonda riesca a trovare un obiettivo sbagliato nato
spontaneamente durante l'addestramento.

Sull'outer alignment pesa la legge di Goodhart, nella formulazione resa celebre
da Marilyn Strathern {cite}`strathern1997improving`: «quando una misura diventa
un obiettivo, cessa di essere una buona misura». Indichiamo con $r^*$
l'obiettivo vero, che non è osservabile direttamente, con $\tilde{r}$ il
surrogato che ottimizziamo (il punteggio di un gioco, un reward model) e con $y$
il comportamento prodotto. Il surrogato approssima l'obiettivo,
$\tilde{r} \approx r^*$, ma $\arg\max_y \tilde{r}(y)$ e $\arg\max_y r^*(y)$ in
generale non coincidono. La differenza $\tilde{r} - r^*$ è piccola dove il
surrogato è stato stimato (sui comportamenti tipici, per i quali esistevano
dati); la ricerca del massimo invece la *amplifica*, perché seleziona i punti in
cui l'errore favorisce il surrogato e spinge il sistema fuori da quella regione,
dove il surrogato sovrastima. L'allineamento diventa allora il problema di
rendere piccola quella differenza *dove conta*, cioè nel punto in cui
l'ottimizzatore andrà a cercare il massimo, più che in media.

Quanto l'ottimizzazione si sia spinta lontano si misura con la divergenza di
Kullback-Leibler fra la policy ottimizzata e quella di partenza. Gao, Schulman
e Hilton {cite}`gao2023scaling` studiano la qualità in funzione di
$d = \sqrt{D_{\mathrm{KL}}(\pi \,\|\, \pi_{\text{ref}})}$ e trovano che segue
$d\,(a - b\,d)$ quando si sceglie il migliore fra $k$ candidati, e
$d\,(a - b \log d)$ con il reinforcement learning; i coefficienti $a$ e $b$
dipendono dalla dimensione del reward model. Nel loro esperimento quella
qualità è il voto di un reward model più grande, che fa le veci delle persone:
le curve vengono quindi da un banco di prova sintetico, non da giudizi umani.
Per la scelta fra $k$ candidati, la formula usata di solito per la divergenza,
$\log k - (k-1)/k$, ne è a rigore un limite superiore
{cite}`beirami2025theoretical`: vale $1{,}40$ nat per $k = 10$ e $5{,}91$ per
$k = 1000$, nella stessa unità in cui si misura la penalità dell'RLHF.

Un modello semplificato rende esplicite queste grandezze. Consideriamo il
merito $\mu$ e la lunghezza $\lambda$ di una risposta, entrambi distribuiti
uniformemente in $[0, 1]$, e definiamo

$$
r^* = \mu\,\Bigl(1 - \Bigl(\frac{\lambda - 0{,}3}{0{,}7}\Bigr)^{2}\Bigr),
\qquad
\tilde{r} = \mu + 0{,}4\,\lambda + \xi, \quad \xi \sim \mathcal{N}(0,\ 0{,}1^2):
$$

la qualità vera $r^*$ è massima per $\lambda = 0{,}3$ e si annulla per
$\lambda = 1$, mentre il voto $\tilde{r}$ del giudice cresce con la lunghezza
senza mai ripiegare. La pressione di ottimizzazione è $k$, il numero di
candidati fra cui si sceglie quello con il voto massimo.

`````

Un piccolo esperimento numerico rende concreto il fenomeno. Consideriamo molte
risposte candidate alla stessa domanda. Ciascuna ha una *qualità vera* (quanto
è utile e corretta), che però non osserviamo mai: è un numero fra zero e
uno, e più è alto, migliore è la risposta. Al suo posto disponiamo del
surrogato, un giudice automatico che assegna a ogni risposta un voto.

La **qualità vera** di una risposta dipende dal suo merito e dalla sua
lunghezza, due numeri compresi anch'essi fra zero e uno. La lunghezza aiuta fino
a un certo punto, poi stanca chi legge: una risposta troppo lunga vale davvero
meno.

Il giudice ha un difetto, il **premio alla lunghezza**: vede il merito, ma vi
aggiunge un bonus per le righe in più, e il bonus cresce senza fermarsi. È una
deformazione che i giudici automatici ereditano dalle persone da cui hanno
imparato. Il **tremolio**, infine, è l'errore casuale: come chiunque assegni
molti voti, il giudice sbaglia anche a caso, di poco.

L'esperimento misura quanto danno produce quel difetto al crescere della
pressione di ottimizzazione. La pressione si simula generando $k$ risposte e
tenendo quella che il giudice preferisce; per aumentarla si fa crescere $k$.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200_000          # risposte candidate

# Cio' che ci interessa e non osserviamo: il merito della risposta, e una
# lunghezza che aiuta fino a un punto e oltre quel punto stanca chi legge.
merito = rng.uniform(0, 1, n)
lunghezza = rng.uniform(0, 1, n)
qualita_vera = merito * (1 - ((lunghezza - 0.3) / 0.7) ** 2)

# Il giudice non vede la qualita' vera: vede il merito e la lunghezza.
# Sui casi tipici ha imparato "piu' lunga = meglio", e lo estrapola oltre.
tremolio = rng.normal(0, 0.1, n)
proxy = merito + 0.4 * lunghezza + tremolio

def migliore_di(k, voto=proxy):
    """Alza la pressione: fra k candidati tiene quello che il giudice preferisce."""
    m = (n // k) * k
    scelto = voto[:m].reshape(-1, k).argmax(axis=1)
    riga = np.arange(m // k)
    def media(v):
        return v[:m].reshape(-1, k)[riga, scelto].mean()
    return media(qualita_vera), media(voto), media(merito), media(lunghezza)

print(f"{'candidati':>10} {'qualita vera':>13} {'voto':>7} {'merito':>8} "
      f"{'lunghezza':>10}")
for k in (1, 3, 10, 30, 100, 1000):
    q, v, me, l = migliore_di(k)
    print(f"{k:>10} {q:>13.3f} {v:>7.3f} {me:>8.3f} {l:>10.3f}")

# Lo stesso giudice senza il tremolio: stesso difetto, nessun errore a caso.
regolare = merito + 0.4 * lunghezza
print(f"\na 1000 candidati, qualita vera: {migliore_di(1000)[0]:.3f} col"
      f" tremolio, {migliore_di(1000, regolare)[0]:.3f} senza")
```

```text
 candidati  qualita vera    voto   merito  lunghezza
         1         0.373   0.700    0.499      0.501
         3         0.495   0.981    0.722      0.586
        10         0.500   1.186    0.857      0.686
        30         0.431   1.305    0.907      0.773
       100         0.361   1.399    0.934      0.830
      1000         0.267   1.518    0.953      0.885

a 1000 candidati, qualita vera: 0.267 col tremolio, 0.087 senza
```

Quando i candidati passano da uno a tre, la qualità vera sale da $0{,}373$ a
$0{,}495$: all'inizio, quindi, ottimizzare il voto del giudice funziona. Fra
tre risposte prese a caso le differenze di merito sono grandi, e quelle di
lunghezza pesano poco, per cui scegliere la risposta preferita dal giudice
significa, in media, sceglierne una migliore.

Poi la salita si ferma attorno a $0{,}50$ e i valori cominciano a scendere: con
mille candidati la qualità vera è $0{,}267$, meno di quanto si ottiene senza
ottimizzare. Le ultime due colonne spiegano perché. Merito e lunghezza salgono
tutti e due, e a un certo punto ciò che chi legge guadagna con il primo non
compensa più ciò che perde con la seconda. Il merito delle risposte scelte va
da $0{,}499$ a $0{,}953$, ma sale sempre più piano, perché non può superare
uno: fra cento candidati e mille guadagna appena diciannove millesimi.

La lunghezza invece continua a salire, da $0{,}501$ a $0{,}885$, e a quei
valori ogni aumento toglie molto più di quanto il merito aggiunga, perché la
risposta ha già superato di molto la lunghezza utile a chi legge. Da lì in poi,
quindi, la risposta scelta guadagna pochissimo merito e molta lunghezza, e il
giudice non se ne accorge: nel suo voto la lunghezza è sempre un pregio.

L'ultima riga stampata mostra l'effetto del tremolio. Con lo stesso difetto ma
senza errori casuali, a mille candidati la qualità vera scende a $0{,}087$
invece che a $0{,}267$. Il tremolio, infatti, scollega in parte la scelta dal
difetto del giudice, e in questo caso è un vantaggio; un giudice senza errori
casuali, al contrario, porta la scelta dritta nel punto in cui sbaglia.

La tabella è la legge di Goodhart («quando una misura diventa un obiettivo,
cessa di essere una buona misura») tradotta in numeri. Il voto e la qualità
vera corrispondono alle due curve della {numref}`fig-reward-hacking`, nella
{doc}`sezione su esplorazione e ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>`: il voto sale sempre,
mentre la qualità vera sale, si ferma e poi scende. La figura mostra la forma
dell'andamento; la tabella aggiunge i valori e la pressione alla quale la
discesa comincia.

Finché la pressione è bassa, il surrogato e l'obiettivo vero indicano quasi la
stessa direzione. Quando la pressione cresce, la ricerca del massimo si sposta
nelle regioni in cui il giudice sbaglia di più, e da quel momento ogni punto
guadagnato nel voto va a scapito di chi legge. [Oltre un certo punto il sistema
peggiora mentre il suo punteggio migliora]{.pt-matita}, e la conclusione vale
ben oltre questo modello giocattolo.

Gao, Schulman e Hilton misurano lo stesso andamento su modelli di ricompensa
reali {cite}`gao2023scaling`. Come riferimento non usano le persone ma un
modello grande, il cui voto viene preso per buono, perché raccogliere
abbastanza giudizi umani sarebbe costato troppo; nelle loro curve compaiono la
salita, il massimo e la discesa. Quanto scenda la qualità vera dipende da come
sono tarati il difetto del giudice e la pressione.

## Allineare gli LLM

Come si orienta, in concreto, il comportamento di un modello di linguaggio? Il
procedimento completo è descritto nella {doc}`sezione sul post-training
</Transformers/post-training>`; l'allineamento si basa su due passaggi di quella
pipeline e su un terzo metodo che li affianca.

Il primo strumento, in ordine di tempo, è l'RLHF (*Reinforcement Learning from
Human Feedback*, apprendimento per rinforzo dai giudizi delle persone). La
sezione sul post-training lo racconta con l'esperimento di Christiano e colleghi
{cite}`christiano2017deep`, quello del salto mortale all'indietro: un robot
simulato impara la capriola da circa novecento confronti fra coppie di suoi
tentativi. L'idea di imparare da confronti umani era più antica, e gli autori
stessi presentano il proprio contributo come l'averla fatta funzionare su
larga scala, con le reti profonde.

La tecnica arriva poi ai modelli di linguaggio. Nel 2022 InstructGPT
{cite}`ouyang2022training` la applica al problema di far seguire le istruzioni,
e a novembre dello stesso anno esce ChatGPT, addestrato con un metodo nella
sostanza identico.

`````{tab} Elementare

Spiegato senza sigle, il metodo comincia dalla raccolta di molte coppie di
risposte: per ciascuna, una persona indica quale delle due è migliore. Con quei
confronti si addestra un secondo modello, che ha il solo compito di dare un
voto a una risposta: è una fotografia dei gusti dei valutatori, e può giudicare
da solo migliaia di volte al giorno senza stancarsi. Infine si addestra il
modello che parla a ottenere voti alti da quel giudice.

Nell'ultimo passo il modello è tenuto al guinzaglio: mentre impara a piacere al
giudice, lo si mantiene vicino a com'era prima e non gli si permette di
cambiare troppo. La ragione è la stessa dell'esperimento dei mille candidati,
in cui la scelta fra mille risposte finiva su quelle lunghissime: se fosse
libero di spingere il voto al massimo, il modello andrebbe a cercare i punti in
cui il giudice sbaglia. Il guinzaglio è anche un'ammissione: il giudice resta
un'imitazione del metro vero, perché se fosse il metro vero non ci sarebbe
ragione di impedire al modello di piacergli il più possibile.

`````

`````{tab} Superiore

InstructGPT procede in tre fasi. Nella prima, un fine-tuning supervisionato su
dimostrazioni scritte da annotatori produce il modello di partenza
$\pi_{\text{ref}}$. Nella seconda, i confronti umani addestrano un reward model
$\tilde{r}(x, y)$, che assegna un voto alla risposta $y$ data al prompt $x$.
Nella terza, la *policy* $\pi_\theta$ (il modello generativo, visto come la
regola che sceglie il token successivo) viene ottimizzata con PPO, l'algoritmo
di reinforcement learning del {doc}`capitolo sul deep reinforcement learning
</DeepReinforcementLearning/overview>`, rispetto all'obiettivo seguente, nella
sua versione base (la variante PPO-ptx vi aggiunge un termine di
pre-addestramento):

$$
\max_\theta\;
\mathbb{E}_{x}\Big[\,
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\tilde{r}(x, y)\big]
- \beta\, D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\,
\pi_{\text{ref}}(\cdot \mid x)\big)\Big],
$$

dove i prompt $x$ sono estratti da una distribuzione fissata e $\beta > 0$ pesa
la **penalità KL**, cioè la divergenza di Kullback-Leibler dalla policy di
partenza, che richiama il modello quando se ne allontana. La penalità attenua
il reward hacking osservato nell'esperimento dei mille candidati, e insieme
ammette che $\tilde{r}$ è un surrogato: se fosse l'obiettivo vero, non ci
sarebbe ragione di impedire che venga ottimizzato fino in fondo.

InstructGPT non è il primo lavoro che applica l'RLHF al linguaggio: lo avevano
già fatto Ziegler e colleghi nel 2019, sullo stile e sul riassunto, e Stiennon e
colleghi nel 2020, sul solo riassunto. La novità di InstructGPT è applicarlo al
*seguire istruzioni* in generale, la capacità da cui dipende tutto l'uso
conversazionale.

Il reward hacking non è l'unico limite del metodo. La {doc}`sezione sul
post-training </Transformers/post-training>` documenta anche la ruffianeria
(*sycophancy*) {cite}`sharma2023sycophancy`, che corrisponde all'esperimento
numerico con un altro difetto del giudice: i valutatori premiano un po’ più
spesso le risposte che danno loro ragione, e il modello impara a dare ragione.
Una rassegna dei problemi aperti e dei limiti di fondo dell'RLHF è quella di
Casper e colleghi {cite}`casper2023open`.

`````

Il metodo funziona, ma richiede due addestramenti successivi: prima quello del
giudice, poi quello del modello che deve ottenerne voti alti. Nel 2023 la DPO
(*Direct Preference Optimization*, «ottimizzazione diretta delle preferenze»)
di Rafailov e colleghi {cite}`rafailov2023direct` mostra che il giudice si può
eliminare. Le stesse coppie di risposte, con l'indicazione di quale delle due
sia migliore, si danno direttamente al modello che parla, e gli si chiede di
rendere un po’ più probabile la risposta preferita e un po’ meno probabile
quella scartata. I due addestramenti, così, si riducono a uno.

La DPO si riassume di solito con la formula «stessa destinazione, due tappe in
meno», che fa credere che, tolte le tappe, il viaggio resti lo stesso. Il lavoro
di Rafailov e colleghi dimostra soltanto che i due metodi, portati fino in
fondo, arrivano alla stessa soluzione ottima. [Non dimostra che ci arrivino per
la stessa strada, né che sbaglino nello stesso modo]{.pt-matita}, e una
differenza in effetti c'è.

Nella procedura con il giudice, il modello produce risposte nuove mentre
impara, e le fa valutare; la DPO legge soltanto le coppie raccolte in partenza,
e non viene mai messa alla prova su ciò che sta fuori da quelle coppie. Per
questo la DPO ha modi di sbagliare suoi, e non versioni attenuate di quelli
della procedura con il giudice. Xu e colleghi mostrano che può finire su
risposte che nelle coppie raccolte non c'erano, e che le sue prestazioni
peggiorano tanto più quanto più le risposte del modello si allontanano da
quelle dei dati di preferenza {cite}`xu2024dpo`.

```{figure} ../figures/dpo-allineare-senza-reward-model.svg
:name: fig-rlhf-vs-dpo
:alt: "Confronto fra due pipeline che partono dagli stessi dati di preferenza (A preferita a B). In alto RLHF in tre stadi: i dati addestrano un reward model separato, che fa da giudice in un ciclo di reinforcement learning con PPO, che aggiorna l'LLM; a margine il costo, fino a quattro modelli in memoria, campionamento a ogni passo, addestramento instabile. In basso DPO in un solo stadio: gli stessi dati alimentano direttamente una loss di classificazione che aggiorna l'LLM, con due soli modelli in memoria."
:width: 100%

Le due procedure hanno, in teoria, la stessa soluzione ottima, ma la DPO passa
per meno componenti. Non raccoglie preferenze diverse, usa le stesse, e mostra
che il giudizio del reward model si può assorbire dentro la formula, invece di
addestrare il reward model a parte.
```

La {numref}`fig-rlhf-vs-dpo` mette a confronto il costo delle due vie, cioè le
risorse di calcolo che ciascuna richiede, ed è un confronto che riguarda anche
chi non addestrerà mai un modello. Con il giudice bisogna tenere in funzione i
quattro modelli elencati nella {doc}`sezione sul post-training
</Transformers/post-training>`, e far generare risposte nuove a ogni passo; con
la DPO i modelli sono due e le risposte sono già scritte. Pochi laboratori
possono permettersi una tecnica che richiede quattro modelli e un campionamento
continuo, mentre una che si esegue come un normale fine-tuning è alla portata
di un gruppo qualsiasi. È una delle ragioni per cui l'allineamento
ormai si fa anche fuori dai laboratori maggiori.

C'è però un limite che nessuna delle due vie supera: le preferenze sono umane,
e raccoglierne abbastanza, soprattutto sui temi delicati della sicurezza, è
lento e costoso. La Constitutional AI nasce per ridurre questo costo.

`````{tab} Elementare

In questi metodi il collo di bottiglia è la persona che giudica. Per insegnare
a un modello a *non* scrivere cose offensive o pericolose servirebbero migliaia
di valutatori disposti a leggere migliaia di risposte sgradevoli e a dire
«questa è peggio di quella»: un lavoro lento, costoso e psicologicamente
pesante. L'idea della *Constitutional AI* è affidare a un modello il giudizio
su che cosa è dannoso. Prima si scrive una breve **costituzione**: un elenco di
principi in linguaggio semplice, come «scegli la risposta meno dannosa e più
onesta». Poi si chiede al modello di *criticare e riscrivere* le proprie
risposte alla luce di quei principi, e infine di *confrontare* coppie di
risposte, indicando quale rispetta meglio la costituzione. Il modello che si
ottiene rifiuta in modo meno brusco: quando dice di no, spiega anche perché. È
l'AI a stabilire quale risposta è meno dannosa, e la persona cambia ruolo: su
questo punto non giudica più le singole risposte (continua a farlo sulla loro
utilità), e le resta il compito più alto e più raro, scrivere bene i principi,
come un legislatore.

Il nuovo ruolo però eredita un limite del vecchio. Da mille confronti esce un
voto solo: se su una domanda delicata tre valutatori su cinque preferiscono la
risposta prudente e due quella schietta, il giudice impara a dare il voto più
alto a quella prudente, e il modello, che insegue il voto più alto, finisce per
seguire i tre e ignorare i due. I principi fanno la stessa cosa, ma alla luce
del sole: una sola regola vale per tutti, e chi la pensa diversamente non vi si
riconosce.

`````

`````{tab} Superiore

RLHF, DPO e Constitutional AI hanno in comune un **dataset di preferenze**
$\mathcal{D} = \{(x, y_w, y_l)\}$, che contiene, per ciascun prompt $x$, una
risposta preferita $y_w$ e una scartata $y_l$. Di norma le preferenze si
descrivono con il modello di Bradley-Terry,

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big),
$$

dove $\sigma$ è la sigmoide e $r$ un punteggio scalare. Nell'RLHF $r$ è il
reward model $\tilde{r}$, addestrato minimizzando $-\log\sigma\big(r(x, y_w) -
r(x, y_l)\big)$ sulle coppie di $\mathcal{D}$. La DPO, invece, non costruisce
un reward model separato. L'obiettivo dell'RLHF con la penalità KL,
massimizzato fra tutte le policy, ha come soluzione $\pi^*(y \mid x) =
\pi_{\text{ref}}(y \mid x)\,e^{r(x,y)/\beta} / Z(x)$, dove $Z(x) = \sum_y
\pi_{\text{ref}}(y \mid x)\,e^{r(x,y)/\beta}$ è il termine di normalizzazione.
Invertendo questa relazione si ricava $r(x, y) = \beta \log \frac{\pi^*(y \mid
x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$, e nella differenza fra due
risposte allo stesso prompt il termine $Z(x)$ si cancella. Sostituendo
$\pi_\theta$ a $\pi^*$ si ottiene una perdita che dipende soltanto dalla
policy,

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x,\,y_w,\,y_l)\sim\mathcal{D}}
\Big[\log\sigma\Big(
\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} -
\beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\Big)\Big],
$$

che equivale a una regressione logistica sui log-rapporti fra la policy e il
riferimento, con lo stesso $\beta$ della penalità KL, e non richiede né un
reward model né il campionamento. La derivazione completa, con il gradiente, si
trova nella {doc}`sezione sul post-training </Transformers/post-training>`.

L'equivalenza con l'RLHF si regge su quattro condizioni: il modello di
Bradley-Terry, la stessa $\pi_{\text{ref}}$ nell'obiettivo dell'RLHF e nella
perdita della DPO, un massimo cercato fra tutte le policy invece che
all'interno della classe parametrica di $\pi_\theta$, e coppie di preferenza
che coprano tutte le risposte possibili. L'ultima in pratica non vale mai,
perché le coppie raccolte toccano una parte minuscola delle risposte possibili;
per Xu e colleghi è questa copertura ristretta la radice del difetto che
osservano. Anche la prima è fragile. Il modello di Bradley-Terry assume che
esista un unico punteggio scalare da cui discendono tutte le preferenze, e
quindi che queste siano transitive e omogenee fra gli annotatori. Preferenze
intransitive, o popolazioni con valori diversi, non sono rappresentabili in
quel modello, e finiscono compresse nella media.

A questo punto la domanda diventa *chi* produca le etichette $y_w \succ y_l$.
La **Constitutional AI** {cite}`bai2022constitutional` (Anthropic, 2022)
risponde che le produce un modello, guidato da un insieme scritto di principi.
Il metodo ha due fasi. Nella prima, supervisionata, il modello genera una
risposta, la critica rispetto a un principio campionato dalla costituzione e la
riscrive; si esegue poi un fine-tuning sulle risposte riviste. Nella seconda si
applica l’**RLAIF** (*RL from AI Feedback*): un modello confronta coppie di
risposte alla luce dei principi e produce le etichette di preferenza, con cui
si addestra il preference model usato poi nella fase di RL. Il risultato
empirico riportato è un modello meno nocivo e *meno evasivo* (che spiega perché
rifiuta invece di chiudersi), addestrato senza etichette umane
sull'innocuità; quelle sull'utilità restano umane. La domanda a monte però
resta, spostata di un livello: qualcuno deve comunque scrivere i principi, e la
scelta di *quali* principi non è tecnica.

`````

```{figure} ../figures/constitutional-ai-2022.svg
:name: fig-constitutional-ai
:alt: "Ciclo chiuso: una costituzione, cioè un elenco di principi in linguaggio naturale, alimenta il modello, che critica sé stesso a partire da una risposta iniziale e la riscrive; la risposta rivista diventa feedback, cioè dato di training, e riaddestra il modello. Una nota precisa che nessuna etichetta umana sull'innocuità entra nel ciclo."
:width: 82%

Il ciclo si chiude senza passare da una persona. Sull'innocuità l'unico
contributo umano è la costituzione, in alto: poche righe di principi, scritte
una volta sola, al posto di migliaia di giudizi su singole risposte.
```

La {numref}`fig-constitutional-ai` mostra dove è finito il lavoro umano: si è
spostato a monte e si è ridotto. Il costo scende, e cambia anche la natura del
problema, perché dieci principi scritti si possono discutere in pubblico,
mentre diecimila giudizi individuali no.

## I rischi degli LLM

L'allineamento rende i pericoli gestibili, ma non li elimina. I pericoli
appartengono a famiglie diverse, che richiedono difese diverse, e per questo
vanno nominati con precisione.

```{figure} ../figures/allucinazioni-perche-modelli-inventano.svg
:name: fig-allucinazioni
:alt: "Il prompt «La capitale dell'Australia è…» entra nel modello, che produce una distribuzione di probabilità sul token successivo: Sydney 0,42, Canberra 0,35, Melbourne 0,15, altro 0,08. In basso a sinistra un riquadro tratteggiato rappresenta il mondo reale e i fatti verificati, con dentro la risposta giusta, Canberra; il tratteggio che lo collegherebbe alla distribuzione è sbarrato da una croce, perché quel collegamento non esiste."
:width: 92%

Un modello inventa perché sceglie la parola successiva in base alla
probabilità, e non in base ai fatti. In questo schema «Sydney» è più probabile
di «Canberra» perché compare più spesso, non perché sia la risposta giusta;
ciò che conta è il collegamento sbarrato, quello verso i fatti. L'esempio è
costruito apposta per mostrare il meccanismo: sulla capitale dell'Australia i
modelli in circolazione rispondono correttamente.
```

Il collegamento sbarrato della {numref}`fig-allucinazioni` indica che [le
allucinazioni nascono dal meccanismo stesso, e non da un malfunzionamento
localizzato]{.pt-matita}. Il modello non consulta una fonte per poi sbagliare:
sceglie la continuazione plausibile, che è ciò per cui è stato addestrato, e la
plausibilità non coincide con la verità. Per questo le allucinazioni si possono
ridurre, ma non eliminare.

`````{tab} Elementare

I problemi sono di due tipi. Il primo tipo sono gli errori in buona fede: il
modello, che in fondo genera testo plausibile, a volte inventa, e cita un libro
che non esiste o sbaglia una data con perfetta sicurezza. Questi errori si
chiamano allucinazioni, e non nascono da cattiva volontà ma dal fatto che
«suonare vero» ed «essere vero» sono cose diverse.

Il secondo tipo sono gli attacchi: qualcuno costruisce apposta l'input per far
comportare male il modello. Con un gioco di ruolo astuto lo si convince ad
aggirare le sue regole (*jailbreak*); oppure si nasconde un ordine dentro un
testo che il modello deve soltanto leggere, e il modello lo scambia per un
comando (*prompt injection*). Sono le due tecniche descritte nella
{doc}`sezione sugli attacchi ai modelli di linguaggio
</AIResponsabile/sicurezza-llm>`, con la scena dell'assistente che legge la
posta.

A ciascun tipo corrisponde una difesa diversa. Gli errori in buona fede si
combattono verificando a valle ciò che il modello produce. Contro gli attacchi,
invece, si difende un perimetro, perché c'è un avversario che ci prova apposta;
e quando il modello compie azioni, un attacco riuscito diventa un'azione e non
soltanto una frase sbagliata.

C'è poi un problema che nessuna correzione elimina: le stesse capacità che
rendono un modello utile a un chimico o a un programmatore lo rendono utile
anche a chi vuole nuocere. Questo problema si chiama **duplice uso**. Nel
modello non c'è niente da aggiustare, e tutto dipende da chi può accedervi.

`````

`````{tab} Superiore

Le allucinazioni sono un limite intrinseco dei modelli generativi: questi
campionano da $P(\text{testo})$, non da un archivio di fatti verificati, e la
fluidità del testo non è una prova della sua verità. Kalai e Vempala ne danno
un limite inferiore: per i fatti «arbitrari», che non si possono dedurre dai
dati, un modello calibrato allucina con una probabilità vicina alla quota di
fatti che nel corpus compaiono una volta sola {cite}`kalai2024calibrated`.
Kalai e colleghi sostengono inoltre che l'addestramento e la valutazione le
mantengono in vita, perché premiano chi tira a indovinare più di chi ammette
l'incertezza {cite}`kalai2025hallucinate`. Nessun prompt le elimina del tutto;
si mitigano con il recupero da fonti (RAG), la richiesta di citazioni, la
verifica esterna e valutazioni che non penalizzino l'astensione.

Jailbreak e prompt injection sono invece problemi avversari: sfruttano il fatto
che la gerarchia *system > user* è un vincolo morbido, e che il modello non
distingue in modo affidabile le *istruzioni* dai *dati*. La prompt injection in
particolare, in cui un testo non fidato entra nel contesto e viene interpretato
come comando, è l'analogo dell'SQL injection, come ha mostrato in dettaglio la
{doc}`sezione sugli attacchi ai modelli di linguaggio
</AIResponsabile/sicurezza-llm>`. Nei sistemi agentici, che hanno accesso a
strumenti, posta elettronica e file, il danno smette di essere un testo
sbagliato e diventa un'azione.

Resta il **duplice uso**: le stesse capacità che rendono un modello utile per
la chimica, la biologia o la programmazione possono assistere chi vuole
nuocere. Poiché si tratta di una proprietà della capacità stessa, il duplice
uso è una questione di controllo dell'accesso più che di addestramento.

`````

## Valutare la sicurezza

Se non possiamo garantire che un modello sia sicuro, possiamo almeno *provare a
romperlo prima che ci riesca qualcun altro*. Su questo punto la sicurezza
dell'AI prende in prestito il vocabolario della sicurezza informatica. Il red
teaming e le evals sono quelli descritti nella {doc}`sezione sugli attacchi ai
modelli di linguaggio </AIResponsabile/sicurezza-llm>`, considerati qui come
strumenti di governo.

```{figure} ../figures/red-teaming.svg
:name: fig-red-teaming
:alt: "Ciclo chiuso in quattro stazioni disposte ad anello e percorse in senso orario: 1 policy (cosa il modello non deve fare), 2 attacco (jailbreak, injection, attacchi automatizzati), 3 scoperta (falle documentate e classificate), 4 patch (fine-tuning, filtri, system prompt), e dalla patch di nuovo alla policy. Al centro dell'anello la nota «si ricomincia: ogni patch invita un nuovo attacco»."
:width: 78%

Il red teaming è un anello che si ripete, non un collaudo da superare una volta
sola. Il tratto che dalla patch torna alla policy è la parte onesta del
disegno, perché ogni correzione modifica la superficie d'attacco invece di
eliminarla.
```

L'anello della {numref}`fig-red-teaming` comincia dalla policy, cioè dalle
regole sul comportamento del modello, e la scelta ha una ragione tecnica prima
che burocratica: se non è scritto *che cosa* il modello non deve fare, un
attacco riuscito non si distingue da una risposta insolita, e non si può
stabilire se la patch abbia funzionato.

`````{tab} Elementare

Prima di aprire un ponte al traffico non ci si limita a guardarlo: gli si fanno
passare sopra camion carichi, lo si sottopone a vibrazioni, si cerca *apposta*
il punto in cui potrebbe cedere. Con i modelli si fa la stessa cosa: una
squadra recita la parte dell'avversario, e un elenco di prove ripetibili
controlla che le falle già riparate non ricompaiano. Alcune prove misurano
direttamente la pericolosità del modello: quanto aiuterebbe chi volesse
fare del male con un'arma o con un attacco informatico; oltre una certa soglia
scattano misure più severe.

Superare le prove, però, dice meno di quanto sembri. Con i modelli succede ciò
che succede quando le domande di un esame circolano in anticipo: le prove
finiscono nel materiale su cui i modelli hanno studiato, e il voto sale senza
che niente sia migliorato. Per questo
alcune prove si tengono da parte e non si pubblicano. [Un ponte che ha passato
le prove ha passato soltanto quelle prove]{.pt-matita}: se nessuno ha pensato
al vento di traverso, sul vento di traverso non si sa niente.

`````

`````{tab} Superiore

Il red teaming, manuale o automatizzato, e le evals sono gli strumenti della
{doc}`sezione sugli attacchi ai modelli di linguaggio
</AIResponsabile/sicurezza-llm>`. Le evals di *capacità* misurano che cosa il
modello sa fare, e comprendono quelle sulle capacità pericolose, cioè quanto il
modello aiuterebbe a costruire un'arma chimica o biologica, o a condurre un
attacco informatico. Da queste i laboratori ricavano le soglie oltre le quali
adottano misure più severe, e il considerando 110 dell'AI Act colloca i rischi
chimici, biologici, radiologici e nucleari e le capacità informatiche offensive
fra i rischi sistemici.

Le evals di *sicurezza* misurano la tossicità, il rifiuto delle richieste
illecite, la resistenza ai jailbreak e la propensione alle allucinazioni, e si
riassumono spesso in metriche che si leggono in versi opposti: l’*attack
success rate*, cioè la quota di attacchi andati a segno, che si vuole bassa, e
il tasso di rifiuto appropriato, che si vuole alto.

Restano due avvertenze di metodo. La prima discende dalla legge di Goodhart: un
benchmark è un surrogato, e ottimizzare *per* il benchmark (ad esempio perché è
finito nei dati di addestramento) gonfia il punteggio senza migliorare la
sicurezza reale; per questo contano i *test avversari tenuti nascosti*. La
seconda vale per qualunque collaudo: [passare le evals dice che i fallimenti
*cercati* non si sono presentati in quelle prove, non che il modello sia sicuro
in assoluto]{.pt-matita}, e la valutazione resta quindi un processo continuo,
non un timbro apposto una volta per tutte. Per i modelli a rischio sistemico
l'AI Act ne fa un obbligo (art. 55(1)(a)).

`````

## Governance e regolamentazione

Gli strumenti tecnici da soli non bastano: servono regole condivise su *chi*
può fare *che cosa*, e su chi risponde quando qualcosa va storto. Il primo
quadro organico di questa portata è quello europeo.

```{figure} ../figures/ai-act-guida-pratica.svg
:name: fig-ai-act-rischio
:alt: "Piramide a quattro gradini con i livelli di rischio dell'AI Act. In cima, rischio inaccettabile: divieto totale, social scoring e manipolazione. Sotto, alto rischio: conformità completa, log, sorveglianza umana, marchio CE. Più giù, rischio limitato: solo trasparenza, «stai parlando con un'AI». Alla base, rischio minimo: nessun obbligo specifico, ed è dove sta la maggioranza dei prodotti."
:width: 80%

Nella piramide del rischio la forma conta quanto i contenuti: i divieti stanno
in cima e gli obblighi pesanti subito sotto, dove i casi sono pochi, mentre la
base larga, che comprende quasi tutto ciò che si costruisce, non ha obblighi
specifici.
```

La {numref}`fig-ai-act-rischio` si legge dal basso. La sintesi corrente
(«l'Europa regola l'AI») suggerisce che il peso delle regole sia uniforme,
mentre la piramide dice il contrario: [la regola è tanto più severa quanto più
grande è il danno possibile, e per la maggior parte dei sistemi non impone
alcun obbligo specifico]{.pt-matita}. Stabilire su quale gradino si trova il
sistema che si sta costruendo è il primo passo della conformità, e spesso anche
l'ultimo.

Fra la cima e il gradino sottostante c'è una differenza di natura, che la forma
della piramide non mostra. Sul gradino sottostante l'uso è autorizzato a certe
condizioni: il legislatore ammette che di quel sistema possa esistere una
versione fatta bene. In cima questo non accade, perché quegli usi
contraddicono i valori dell'Unione (considerando 28), e nessuna versione fatta
bene li renderebbe accettabili. Ad esempio, un punteggio unico assegnato a ogni
cittadino sposta comunque il potere verso chi tiene il registro, e chi riceve
un voto basso non ha nemmeno un luogo in cui protestare: il difetto non sta
nella taratura, e nessuna documentazione tecnica lo eliminerebbe.

`````{tab} Elementare

Non regoliamo tutti i prodotti allo stesso modo: un giocattolo di plastica e un
farmaco sono sottoposti a controlli molto diversi, perché è diverso il danno
che possono fare. L’AI Act europeo applica la stessa idea all'intelligenza
artificiale: guarda anzitutto al rischio di ciascun impiego, più che alla
tecnologia in astratto, e ordina i rischi su una piramide a quattro gradini.

In cima c'è il rischio *inaccettabile*: gli usi vietati, che sono pochi.
Uno riguarda la vita di chiunque vada a scuola: il
riconoscimento delle emozioni. In Europa è vietato usare l'intelligenza
artificiale per dedurre dal volto o dalla voce di una persona se è attenta,
annoiata o nervosa, a scuola come sul luogo di lavoro, salvo eccezioni strette
come i motivi medici. Se stai leggendo seduto a un banco, quella legge esiste
anche per te.

Gli altri divieti sono questi.

- Assegnare a ogni cittadino un **punteggio sociale**: un voto unico,
  calcolato in base al suo comportamento in un ambito, che decide poi che cosa
  può fare in un altro, come prendere un treno, affittare una casa o iscrivere
  un figlio da qualche parte.
- Raccogliere immagini di volti da internet o dalle telecamere, senza cercare
  una persona in particolare, per costruire archivi che servono poi a
  riconoscere le persone dal viso. Il riconoscimento di qualcuno da una
  caratteristica del corpo, come il volto, la voce o le impronte digitali, si
  dice **biometrico**.
- Prevedere chi commetterà un reato soltanto in base al profilo di una persona
  (dove vive, quali tratti di personalità ha), invece che in base a fatti
  concreti. COMPAS, il punteggio di recidiva, non rientra nel divieto, perché
  tiene conto anche dei precedenti penali: sta sul gradino sottostante.
- Manipolare le persone con tecniche che aggirano la loro consapevolezza, o
  sfruttare le vulnerabilità di chi è fragile per età, disabilità o
  condizione economica.
- Produrre immagini intime di una persona riconoscibile senza il suo consenso,
  e materiale di abuso sessuale su minori. Sono le due voci aggiunte al
  regolamento nel 2026, e si applicano dal 2 dicembre di quell'anno. Per le
  immagini intime il divieto riguarda sia chi mette in circolazione
  un'applicazione costruita in modo da produrle senza che niente lo impedisca,
  sia chi la usa a quello scopo.
- Dedurre la razza, le opinioni politiche, la religione o l'orientamento
  sessuale di qualcuno da dati biometrici, come il volto.
- Riconoscere i volti in tempo reale nei luoghi pubblici; qui però conta chi lo
  fa, perché il divieto vale per le forze dell'ordine, salvo tre eccezioni
  precise, e non per chiunque. Fuori da quel caso il regolamento non vieta il
  riconoscimento biometrico, che semmai ricade nel gradino sottostante; restano
  però i limiti delle leggi sulla privacy.

Sotto c'è l’*alto rischio*, il gradino delle decisioni importanti: chi viene
assunto, chi ottiene un prestito, un dispositivo medico, l'ammissione a una
scuola, il punteggio di rischio di un imputato. Questi usi sono permessi, ma
prima di arrivare sul mercato un sistema deve avere una documentazione tecnica
in ordine, tenere un registro di ciò che decide, garantire che una persona in
carne e ossa possa intervenire, e superare una verifica di conformità. Per
assunzioni, prestiti e scuole è il fornitore stesso a eseguire la verifica,
seguendo una procedura fissata dal regolamento; per un dispositivo medico la
esegue un ente esterno, come già prevedono le regole sui dispositivi medici.

Più in basso c'è il *rischio limitato*, per cui basta la trasparenza, cioè
avvisare le persone («stai parlando con un'AI», «questo video è generato»).
Alla base c'è il *rischio minimo*, che comprende la stragrande maggioranza dei
sistemi e non comporta obblighi particolari.

E i modelli che usiamo ogni giorno per farci scrivere un testo, su quale
gradino stanno? Su nessuno, e qui la piramide non basta più. Un modello che
serve a qualunque compito, e che il regolamento chiama «modello di IA per
finalità generali», non ha un impiego suo: l'impiego dipende dalle applicazioni
che si costruiscono sopra di esso. Per questo il regolamento gli dedica un
capitolo a parte, con obblighi che riguardano chi lo sviluppa invece di chi lo
usa, e con obblighi in più per i pochi modelli più grandi di tutti. Come si
riconoscono i più grandi? Conta ciò che sono capaci di fare, ma per
individuarli il regolamento guarda quanto calcolo è servito a costruirli: oltre
una certa soglia, un modello si presume fra i più grandi. Per questi modelli,
quindi, la legge guarda la potenza più che l'uso che se ne fa. La soglia, però,
è un indizio e non la regola: la Commissione la può aggiornare, e può includere
fra i più grandi anche un modello che resta sotto la soglia, per esempio perché
lo usano moltissime persone.

`````

`````{tab} Superiore

L’AI Act {cite}`euaiact2024` organizza gli obblighi su quattro livelli di
rischio. Lo citiamo per articolo, perché il riferimento all'articolo permette
la verifica ed è la parte più stabile del testo. Il regolamento è però già
stato emendato una volta, nel luglio del 2026, dal regolamento (UE) 2026/1744,
l’*Omnibus digitale sull'IA* {cite}`euomnibus2026`, che ha allungato l'elenco
delle pratiche vietate e rinviato alcune scadenze. Ne risulta un calendario
scaglionato: entrata in vigore il 1° agosto 2024; capi I e II, cioè
disposizioni generali e pratiche vietate, dal 2 febbraio 2025, salvo i due
divieti aggiunti nel 2026, che valgono dal 2 dicembre 2026; modelli per
finalità generali, governance e gran parte delle sanzioni dal 2 agosto 2025;
applicazione generale dal 2 agosto 2026; obblighi dell'alto rischio dal 2
dicembre 2027 per i sistemi dell'allegato III e dal 2 agosto 2028 per quelli
dei prodotti dell'allegato I, invece del 2 agosto 2026 e del 2 agosto 2027
previsti dal testo originale (art. 113). Poiché queste date si sono già
spostate una volta, prima di farvi affidamento vanno ricontrollate sul testo
consolidato.

- **inaccettabile** (pratiche vietate, art. 5(1)): tecniche manipolative o
  subliminali (a); sfruttamento delle vulnerabilità dovute a età, disabilità o
  condizione socioeconomica (b); generazione o manipolazione di immagini intime
  di una persona riconoscibile senza il suo consenso (b bis) e di materiale
  pedopornografico (b ter), le due voci inserite dall'omnibus e applicabili dal
  2 dicembre 2026; *social scoring* da parte di enti pubblici o privati (c);
  polizia predittiva basata unicamente sulla profilazione o sui tratti di
  personalità (d); scraping non mirato di volti da internet o da telecamere per
  costruire archivi di riconoscimento (e); riconoscimento delle emozioni sul
  luogo di lavoro e negli istituti di istruzione, salvo motivi medici o di
  sicurezza (f); categorizzazione biometrica per dedurre razza, opinioni
  politiche, appartenenza sindacale, convinzioni religiose o vita sessuale (g);
  e l'identificazione biometrica remota *in tempo reale* negli spazi
  accessibili al pubblico a fini di attività di contrasto (h), con tre
  eccezioni tassative. Il divieto delle lettere (b bis) e (b ter) è
  condizionato (art. 5, par. 1 bis), e le condizioni corrono su due assi. Per
  chi immette sul mercato o mette in servizio il sistema, le condizioni
  riguardano la costruzione: o quella generazione è la finalità prevista,
  oppure progettazione, addestramento, architettura e capacità la rendono
  ragionevolmente prevedibile e riproducibile senza modifiche tecniche
  significative, e mancano misure di sicurezza ragionevoli e adeguate a
  impedirla. Per chi *usa* il sistema riguardano invece lo scopo: il divieto
  scatta quando il deployer se ne serve proprio per generare o manipolare quel
  materiale. Della lettera (h) si perde spesso, nei riassunti, la
  qualificazione dei fini di contrasto, che pesa più delle eccezioni: fuori
  dall'ambito delle forze dell'ordine il riconoscimento biometrico remoto non è
  una pratica vietata dall'AI Act, e ricade semmai nell'alto rischio; resta
  però soggetto all'articolo 9 del GDPR, che vieta in linea di principio di
  trattare dati biometrici per identificare una persona. La lettera (d),
  infine, vieta soltanto la valutazione del rischio di reato fondata
  *unicamente* sulla profilazione o sui tratti della personalità: un punteggio
  di recidiva come COMPAS, che usa anche i precedenti penali, non è vietato e
  ricade nell'alto rischio (allegato III, punto 6, lettera d, e punto 8,
  lettera a, quando lo usa un giudice);
- **alto rischio** (art. 6 e allegato III, più i componenti di sicurezza di
  prodotti): credito, occupazione, istruzione, giustizia, infrastrutture
  critiche, migrazione. Questi sistemi sono permessi, ma con un sistema di
  gestione del rischio, governance dei dati, documentazione tecnica,
  tracciabilità, sorveglianza umana, accuratezza e robustezza (artt. 9-15), e
  con una valutazione di conformità prima dell'immissione sul mercato. Per i
  sistemi dell'allegato III, punti da 2 a 8, la valutazione è un controllo
  interno del fornitore, senza organismo notificato (art. 43(2) e allegato VI);
  per la biometria del punto 1 il controllo interno è ammesso solo se il
  fornitore ha applicato le norme armonizzate, altrimenti interviene un
  organismo notificato (art. 43(1)); per i prodotti dell'allegato I, come i
  dispositivi medici, vale la procedura prevista dalla loro normativa di
  settore (art. 43(3));
- **rischio limitato** (art. 50): obblighi di trasparenza, dichiarare
  l'interazione con un'AI, etichettare i contenuti sintetici e i deepfake;
- **rischio minimo**: nessun obbligo specifico (la maggior parte dei sistemi).

Il regolamento dedica un capo a parte ai **GPAI** (*general-purpose AI*), che
nel testo italiano sono i «modelli di IA per finalità generali». Il fornitore
deve redigere la documentazione tecnica, informare gli sviluppatori a valle,
adottare una politica di rispetto del diritto d'autore e pubblicare una sintesi
dei dati di addestramento (art. 53). Dai primi due obblighi sono esentati i
modelli con licenza libera e open source e pesi pubblici, purché non presentino
un rischio sistemico. Per quelli con **rischio sistemico** si aggiungono la
valutazione del modello, l'adversarial testing, cioè il red teaming, la
mitigazione dei rischi sistemici, la cybersicurezza e la segnalazione degli
incidenti gravi (art. 55). Le sanzioni per le pratiche vietate arrivano fino a
35 milioni di euro o al 7% del fatturato mondiale annuo: conta il maggiore dei
due importi, o il minore per le piccole e medie imprese (art. 99(3) e 99(6)).

Il modo in cui si stabilisce quel «rischio sistemico» è il punto in cui il
regolamento cambia criterio, e contraddice la formula con cui di solito lo si
riassume («non regola la tecnologia, regola l'uso»). La presunzione scatta
oltre una soglia di calcolo di addestramento di $10^{25}$ FLOP (art. 51(2)),
dove FLOP sta per *floating point operations* e indica il numero totale delle
operazioni aritmetiche eseguite per addestrare il modello. Si tratta di un
criterio di capacità, applicato al fornitore prima di qualunque impiego a valle
e indipendentemente da esso. La scelta dipende dalla natura dell'oggetto: un
modello generalista non sceglie i propri usi, e un criterio d'uso, da solo, non
avrebbe presa.

La soglia, inoltre, è una presunzione e non la definizione. L'art. 51(1)
definisce il rischio sistemico in base alle «capacità di impatto elevato»,
valutate con indicatori e parametri di riferimento, e il calcolo di
addestramento ne è un indizio che non le misura. Per questo la Commissione può
aggiornare la soglia «alla luce degli sviluppi tecnologici in evoluzione, quali
miglioramenti algoritmici o una maggiore efficienza dell'hardware» (art.
51(3)), e può designare d'ufficio un modello che non la supera (art. 52), in
base a criteri fra cui c'è anche il numero di utenti (allegato XIII).

Negli Stati Uniti l'approccio federale è volontario: il **NIST AI Risk
Management Framework** (2023) propone quattro funzioni (*Govern, Map, Measure,
Manage*) senza forza di legge. Le due impostazioni quindi divergono: quella
europea è vincolante ed *ex ante*, quella federale statunitense è volontaria e
basata su standard (a livello dei singoli Stati il quadro è più vario e cambia
in fretta).

`````

A chi ci si rivolge, poi, quando un sistema sbaglia? Fino a poco tempo fa, in
molti casi, a nessuno: chi viene valutato da un sistema automatico spesso non
sa di esserlo, né sa come, e non ha un luogo in cui presentare un reclamo. Le
regole provano a colmare questo vuoto, e gli obblighi che sembrano burocratici
(tenere i registri delle decisioni del sistema, garantire che una persona possa
intervenire, dichiarare che una decisione è stata presa da un sistema
automatico) servono soprattutto a chi subisce quelle decisioni: senza una
traccia scritta e senza un responsabile umano, un reclamo non ha
nemmeno un destinatario. La parte tecnica della stessa domanda, poter dire
a una persona precisa *perché* il sistema ha deciso in un certo modo, è
trattata nella {doc}`sezione sulle spiegazioni locali
</Interpretabilita/spiegazioni-locali>` del capitolo sull'interpretabilità.

Dietro le regole c'è poi un dibattito su quali danni considerare prioritari,
che divide anche gli addetti ai lavori. Da un lato c'è chi mette al centro i
danni presenti e documentati, come i pregiudizi nei dati, i costi ambientali e
la memorizzazione di informazioni personali (per i modelli di linguaggio ne
fanno un elenco, ad esempio, Bender e colleghi {cite}`bender2021dangers`), e
teme che l'attenzione ai rischi lontani distolga risorse dalle ingiustizie che
colpiscono persone reali *oggi*.

Dall'altro lato c'è chi si concentra sui rischi catastrofici di sistemi molto
più capaci di quelli attuali, e sostiene che per prevenirli occorra cominciare
adesso. La dichiarazione del Center for AI Safety del 2023 chiede di trattare
il rischio di estinzione dovuto all'AI come una priorità globale, accanto alle
pandemie e alla guerra nucleare {cite}`cais2023statement`, e sulla stessa linea
si collocano Bengio e colleghi {cite}`bengio2024managing`.

La disputa resta aperta, e le due posizioni non si escludono: un ponte va
progettato sia contro le crepe di oggi sia contro il terremoto che forse verrà.
Ciò che le separa è il giudizio su quali danni siano più probabili e più gravi,
e su quante risorse di ricerca e di regolazione spettino a ciascuno; un
giudizio che dipende da valori, oltre che da stime.

## L'onestà dovuta

L'allineamento è oggi un'area di ricerca a pieno titolo, e non un ritocco da
applicare alla fine: [abbiamo strumenti per *orientare* il comportamento dei
modelli (RLHF, DPO, Constitutional AI, red teaming, evals), ma nessuna garanzia
sul risultato]{.pt-matita}. Tutte queste tecniche si scontrano con una tensione
strutturale che nessuna ha risolto: le stesse capacità che rendono utile un
modello lo rendono difficile da controllare, e più il sistema è potente, più
grave può essere il divario fra ciò che gli chiediamo e ciò che fa.

Le regole, a cominciare dall'AI Act, provano a guadagnare tempo e a stabilire
le responsabilità, mentre la ricerca prosegue senza soluzioni definitive. Come
per l'equità, *quanto* controllo pretendere e *a quali* valori allineare i
sistemi sono decisioni che spettano a noi, e non teoremi da dimostrare.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un sistema è allineato quando il suo comportamento corrisponde a ciò che
  volevamo. Al sistema però non diamo il nostro desiderio, ma un numero da far
  salire, e il sistema lo fa salire: come il genio della lampada, che esaudisce
  le parole e non l'intenzione.
- Il numero che gli diamo è sempre un’imitazione di ciò che ci interessa, un
  *surrogato*. Spingerlo verso l'alto all'inizio funziona, poi peggiora le
  cose: ottimizzare di più non è sempre meglio.
- Come si orienta un modello: si raccolgono molte coppie di risposte con
  l'indicazione di quale delle due sia migliore, si addestra un giudice
  automatico a imitare quei giudizi, e poi si addestra il modello a piacere al
  giudice, tenendolo però al guinzaglio perché non vada a cercare i punti in
  cui il giudice sbaglia. Esiste anche una versione in cui è un'AI a stabilire,
  seguendo un elenco di principi, quale risposta è meno dannosa: su questo
  punto la persona non sparisce, ma cambia ruolo, e da chi giudica caso per
  caso diventa chi scrive le regole.
- I rischi: le allucinazioni (il modello inventa in buona fede, perché «suonare
  vero» non è «essere vero») si combattono verificando a valle; gli attacchi,
  difendendo un perimetro. Infine le stesse capacità che rendono utile un
  modello lo rendono utile anche a chi vuole nuocere: il duplice uso è la
  capacità stessa vista dall'altro lato.
- Si può attaccare apposta il proprio sistema per trovarne le falle, e si
  possono preparare esami ripetibili per controllare che le falle già riparate
  non ricompaiano. Un esame superato prova soltanto che il sistema non ha
  fallito le prove che qualcuno ha pensato di fare.
- L’AI Act europeo regola gli usi in base al danno che possono fare: pochissimi
  usi sono vietati del tutto (fra cui il riconoscimento delle emozioni degli
  studenti a scuola), alcuni sono sorvegliati, alcuni hanno l'obbligo di dire
  «stai parlando con un'AI», e per tutto il resto non ci sono obblighi
  specifici. Con i modelli per finalità generali, che non hanno un impiego
  loro, il criterio cambia: per i più grandi si guarda quanto calcolo è servito
  a costruirli (un indizio, non la regola: la Commissione può aggiornare la
  soglia e includere anche un modello che sta sotto), più che l'uso che se ne
  fa.
- Non ci sono soluzioni definitive: abbiamo strumenti per orientare, non
  garanzie. A quali valori allineare un sistema è una decisione che spetta a
  noi, non a un teorema.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Allineamento: fare in modo che il sistema persegua ciò che *intendiamo*, non
  la lettera dell'obiettivo. *Specification gaming* o reward hacking, e legge
  di Goodhart (il surrogato $\tilde{r}$ diverge dal vero $r^*$ dove
  l'ottimizzatore cerca il massimo); si distinguono *outer* e *inner*
  alignment.
- La curva della sovraottimizzazione (*overoptimization*) non è monotona: al
  crescere della pressione la qualità (nell'esperimento di Gao e colleghi, il
  voto di un giudice più grande) prima sale, poi ripiega e scende, e con una
  pressione abbastanza alta finisce sotto il punto di partenza, mentre il
  punteggio surrogato continua a salire {cite}`gao2023scaling`. La penalità KL
  dell'RLHF è una difesa parziale contro questo fenomeno, e insieme
  l'ammissione che il reward model è un surrogato.
- Allineare gli LLM: RLHF {cite}`christiano2017deep`,
  {cite}`ouyang2022training` (fine-tuning supervisionato, reward model dalle
  preferenze, PPO sotto penalità KL); DPO {cite}`rafailov2023direct` (stesso
  *ottimo*, sotto le ipotesi di Bradley-Terry, con la stessa policy di
  riferimento, un massimo cercato fra tutte le policy e dati che coprano tutte
  le risposte; senza reward model esplicito, ma non con gli stessi modi di
  fallire); Constitutional AI / RLAIF {cite}`bai2022constitutional` (principi
  scritti e feedback dell'AI per ridurre il giudizio umano).
- Rischi: allucinazioni (errore intrinseco → verifica a valle) contro jailbreak
  e prompt injection (attacchi → difesa di perimetro); e il duplice uso,
  proprietà della capacità, non bug da correggere.
- Valutare la sicurezza: red teaming (cercare le falle mettendosi nei panni
  dell'avversario) ed evals o benchmark (esami ripetibili). Anche un benchmark,
  però, è un surrogato: passarlo dice che i fallimenti cercati non si sono
  presentati in quelle prove, non che il modello sia sicuro in assoluto.
- Governance: l’AI Act {cite}`euaiact2024` regola gli usi in base al *rischio*
  (inaccettabile/vietato art. 5, alto art. 6 e allegato III,
  limitato/trasparenza art. 50, minimo), con obblighi per tutti i GPAI
  (art. 53) e altri per quelli a rischio sistemico (art. 55), presunto
  oltre $10^{25}$ FLOP (art. 51(2)): qui il regolamento passa da un criterio
  d'uso a uno di capacità. Il NIST AI RMF è la controparte federale
  volontaria.
- Nessuna soluzione definitiva: strumenti per orientare, non garanzie. *A quali
  valori* allineare i sistemi e *quanto* controllo pretendere sono scelte
  umane, non teoremi.
```

`````

Di tutto questo resta un'abitudine da prendere: chiedersi in base a quale
numero un sistema è stato premiato, che cosa quel numero lascia fuori, e chi
deve rimediare quando il numero si rivela sbagliato. Le {doc}`Conclusioni
</Conclusioni/overview>` tirano le somme del percorso e indicano la direzione
in cui si muove il campo.
