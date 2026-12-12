---
titolo_ricerca: "Multi-armed bandit: esplorare o sfruttare"
descrizione: "Il problema del bandit a più braccia: il costo di essere avidi,
  tre modi di esplorare meglio e il Thompson sampling, provati su duemila
  banchi."
---
# Il problema più semplice: i bandit a più braccia

Nel 1933, sulle pagine della rivista *Biometrika*, William R. Thompson pone una
domanda nata da un problema pratico {cite}`thompson1933likelihood`. In una
sperimentazione clinica si dividono i pazienti fra due trattamenti e si aspetta
la fine per sapere quale dei due funzioni meglio. Già a metà strada, però, i
dati lasciano intuire quale sia il migliore, e intanto metà dei pazienti
continua a ricevere il trattamento che sta dando risultati peggiori: è il costo
che si sostiene per arrivare alla certezza. Thompson si chiede se questo costo
si possa ridurre assegnando via via più pazienti al trattamento che sta andando
meglio, senza smettere per questo di raccogliere prove sull'altro.

Thompson propone di assegnare ogni paziente tirando a sorte, ma con un dado
truccato, in cui il trattamento che ha più probabilità di essere il
migliore esce più spesso. Questa probabilità non è nota, e si stima dalle prove
raccolte fino a quel momento; per questo, a ogni nuovo paziente, il dado si
trucca di nuovo. Il trattamento che va meglio riceve così più pazienti, ma
nessuno dei due viene scartato finché resta un dubbio.

L'idea resta quasi ignorata per decenni. Oggi porta il nome del suo autore,
*Thompson sampling*, ed è uno dei metodi con cui un sito manda più visitatori
alla versione di una pagina che sta rendendo di più.

Il nome con cui si indica oggi il problema di Thompson viene dal casinò. In
inglese la slot machine si chiama *one-armed bandit*, «bandito con un braccio
solo»: il braccio è la leva, e il bandito è la macchina, che alla lunga si
porta via i soldi del giocatore. Una fila di macchine, ciascuna con una
probabilità di vincita diversa e ignota, è un **bandito a più braccia**, in
inglese *multi-armed bandit*, che tutti abbreviano in *bandit*. Nel problema di
Thompson le leve, o braccia, sono i trattamenti, e la domanda è quale leva
tirare e quante volte, sapendo che ogni tiro usato per informarsi è un tiro
sottratto al guadagno.

È il dilemma fra esplorare e sfruttare, che qui però compare isolato da tutto
il resto: non c'è uno stato che cambia, non ci sono conseguenze che arrivano
molte azioni dopo, e non bisogna stabilire quale azione di una lunga catena
abbia meritato il risultato. Prima del metodo di Thompson esaminiamo le
strategie che riassumono ogni leva in un solo numero, più semplici da
descrivere e da programmare.

## Un solo stato, molte leve

`````{tab} Elementare

Hai davanti dieci leve allineate, e mille tiri a disposizione. A ogni tiro una
leva ti dà un punteggio, ogni volta diverso: in media qualche leva è generosa e
qualcuna avara, ma quali siano non lo sai. Sono punti e non denaro, e possono
anche essere negativi. Non puoi andartene: devi tirare comunque, e resta da
decidere *quale* leva.

La situazione in cui ti trovi si chiama stato. In un videogioco, ad esempio, lo
stato è la schermata, che cambia a ogni mossa; qui è la fila delle dieci leve,
che resta la stessa qualunque cosa tu faccia. Lo stato, quindi, è uno solo.

Per decidere hai un quaderno, con una pagina per ogni leva. Su ogni pagina c'è
una riga sola: quanto quella leva ha reso in media finora, cioè la tua stima.
Dopo due tiri non vale niente, ma migliora a mano a mano che tiri. A ogni tiro
aggiorni la stima, invece di rifare da capo la somma di tutti i tiri. La
differenza fra quanto hai appena incassato e quanto c'era scritto è la
sorpresa, e tu correggi la stima di una frazione di quella sorpresa: la
frazione, che scegli tu fra zero e uno, si chiama **passo**.

> stima nuova = stima vecchia + passo × (incasso appena visto − stima vecchia)

Con il passo a zero la matita non si muove mai; con il passo a uno cancelli
tutto e scrivi soltanto l'ultimo tiro. Ritroverai questa regola in molti
metodi che imparano qualcosa.

Prendi ad esempio la terza leva. La sua pagina parte da $0$, e la leva dà due
incassi, prima $4$ e poi $6$. Se a ogni tiro accorci il passo, scegliendolo
pari a "uno diviso il numero di volte che hai tirato questa leva", la riga ti
dà la media di tutti i tiri. Al primo tiro il passo è $1/1 = 1$ e scrivi
$0 + 1 \times (4 - 0) = 4$; al secondo il passo è $1/2$ e scrivi
$4 + 0{,}5 \times (6 - 4) = 5$, che è appunto la media fra $4$ e $6$.

Tieni ora il passo fisso a un mezzo, con la stessa pagina e gli stessi incassi.
Dopo il $4$ scrivi $0 + 0{,}5 \times (4 - 0) = 2$, e dopo il $6$ scrivi
$2 + 0{,}5 \times (6 - 2) = 4$.

Questa volta il risultato, $4$, non è la media, che sarebbe $5$. Metà del
risultato viene dal $6$ appena visto ($0{,}5 \times 6 = 3$), un quarto dal $4$
di prima ($0{,}25 \times 4 = 1$), e l'ultimo quarto spetta allo zero da cui la
pagina era partita, che occupa un posto senza contribuire niente. In generale,
a ogni tiro il peso dei tiri passati cala della stessa frazione: con il passo a
un mezzo il peso di un vecchio tiro si dimezza a ogni tiro nuovo, con un passo
più corto cala più lentamente. Insieme ai tiri passati perde peso anche quello
zero iniziale, che nessuna leva ha mai dato. Il passo fisso ti serve quando le
leve cambiano comportamento mentre giochi, cosa che fuori dal casinò succede
sempre.

Alla lunga i due modi di aggiornare la stima si separano. Con il passo che si
accorcia, ogni tiro corregge la stima meno del precedente, e alla fine la stima
si ferma sul valore vero della leva, cioè su quanto la leva rende in media. Con
il passo fisso, invece, l'ultimo tiro pesa sempre allo stesso modo, e la stima
continua a oscillare attorno al valore vero anche se la leva non è cambiata
affatto.

Da un buon passo si chiedono allora due cose, in contrasto fra loro. La prima è
che non si accorci troppo in fretta: tutti i passi, sommati, devono bastare a
portare la stima dovunque serva, e un passo che diventasse minuscolo dopo pochi
tiri la lascerebbe ferma vicino allo zero da cui era partita. La seconda è che
si accorci abbastanza da smettere di inseguire la fortuna dell'ultimo tiro.

[Il passo pari a uno diviso il numero di tiri soddisfa entrambe le richieste,
mentre il passo fisso soddisfa solo la prima, e per questo continua a inseguire
l'ultimo tiro per sempre]{.pt-matita}. È un difetto se le leve non cambiano
mai, e un pregio se cambiano.

`````

`````{tab} Superiore

Consideriamo un problema con $k$ azioni. Ogni azione $a$ ha un valore vero
$q_*(a) = \mathbb{E}[R_t \mid A_t = a]$, ignoto, e ogni ricompensa osservata è
una realizzazione rumorosa attorno a quel valore. Lo stato è assente, nel senso
che la distribuzione delle ricompense non dipende da ciò che è accaduto prima.
In altri termini, un bandit è un MDP con un solo stato.

Negli indici delle ricompense si nasconde una trappola classica. In assenza di
stato la ricompensa dell'azione $A_t$ si indica con $R_t$, perché non c'è uno
stato successivo con cui allineare l'indice; dai processi decisionali di Markov
in poi, dove lo stato c'è, la stessa ricompensa si scriverà $R_{t+1}$, come
nella panoramica. È la convenzione di Sutton e Barto, comoda in entrambi i
casi, ma va tenuta presente quando si confrontano le formule dei bandit con
quelle degli MDP.

La stima naturale di $q_*(a)$ è la **media campionaria**

$$
Q_t(a) = \frac{\sum_{i<t} R_i \cdot \mathbb{1}[A_i = a]}{\sum_{i<t}
\mathbb{1}[A_i = a]},
$$

dove $\mathbb{1}[\cdot]$ vale $1$ quando la condizione è vera e $0$ altrimenti.
Il numeratore somma quindi le sole ricompense ottenute scegliendo $a$, e il
denominatore conta quante volte $a$ è stata scelta.

La media si può calcolare in forma incrementale, senza conservare in memoria la
storia delle ricompense. Se $Q_n$ è la stima dopo $n-1$ tiri della stessa leva e
$R_n$ è l’$n$-esima ricompensa, si ha

$$
Q_{n+1} = Q_n + \frac{1}{n}\big(R_n - Q_n\big).
$$

È la forma canonica di molte regole di apprendimento,
*stima $\leftarrow$ stima $+$ passo $\cdot$ errore*. La stessa forma ricompare
identica nell'apprendimento per differenze temporali (TD), dove l'errore è
l'errore TD, ed è simile alla discesa del gradiente, dove il passo è il
learning rate.

Se invece si sostituisce $1/n$ con un passo costante $\alpha \in (0,1]$, si
ottiene

$$
Q_{n+1} = (1-\alpha)^n Q_1 + \sum_{i=1}^{n} \alpha (1-\alpha)^{n-i} R_i ,
$$

cioè una **media pesata esponenzialmente sul recente**, in cui il peso di ogni
ricompensa decresce geometricamente quanto più la ricompensa è lontana nel
passato. In un problema stazionario la stima tende in media a $q_*(a)$; se però
le ricompense sono rumorose, la sua varianza non si annulla, perché la stima
continua a inseguire l'ultimo tiro, e quindi non converge. La media pesata è
utile quando il problema non è stazionario, cioè quando $q_*(a)$ cambia nel
tempo: in quel caso l'obiettivo è appunto seguire le ricompense recenti.

Il criterio che distingue i due casi è lo stesso su cui si fonda la garanzia di
convergenza del {doc}`Q-learning <q-learning>`: una successione di passi
$\alpha_n$ porta la stima al valore vero se soddisfa le **condizioni di
Robbins-Monro**

$$
\sum_{n=1}^{\infty} \alpha_n = \infty,
\qquad
\sum_{n=1}^{\infty} \alpha_n^2 < \infty :
$$

la prima condizione chiede che i passi restino abbastanza grandi da lasciarsi
alle spalle qualunque punto di partenza; la seconda chiede che si riducano
abbastanza in fretta da smettere di inseguire il rumore. Il passo $1/n$ le
soddisfa entrambe, perché $\sum 1/n$ diverge e $\sum 1/n^2$ converge. [Un passo
costante $\alpha$ soddisfa la prima e viola la seconda, e con ricompense
rumorose la stima non converge]{.pt-matita}; è questa proprietà a renderlo
adatto ai problemi non stazionari. Le condizioni sono sufficienti, ma
non necessarie: con ricompense deterministiche converge anche il passo
costante.

`````

## Il costo di essere avidi

Un agente **avido** (*greedy*) tira sempre la leva con la stima più alta.
All'inizio, però, [la stima più alta è quasi sempre sbagliata, e l'errore si
conferma da sé]{.pt-matita}. Se ad esempio la leva migliore ha avuto sfortuna
nei primi due tiri, la sua stima resta bassa; la leva allora non viene più
scelta, e la sua stima non viene più corretta. L'agente si chiude così in una
convinzione senza aver mai raccolto le prove che potrebbero smentirla.

Quanto costi questo errore si misura su un banco di prova, sempre lo stesso:
quello di Sutton e Barto {cite}`sutton2018reinforcement`, i due autori del
manuale classico della materia.

`````{tab} Elementare

Il banco di prova ha dieci leve e mille tiri in tutto. Ogni leva ha un suo
**valore vero**, cioè quanto rende in media. Prima di cominciare, chi ha
costruito l'esperimento estrae a sorte i dieci valori, tutti attorno allo zero:
qualche leva rende un po’ più di zero, qualcuna un po’ meno, nessuna
moltissimo.

Quando tiri una leva incassi il suo valore vero più un errore casuale, che di
solito sta fra meno uno e più uno. Per questo due tiri della stessa leva danno
numeri diversi, e all'inizio le tue stime non valgono niente. Con
dieci leve estratte una volta sola, inoltre, il risultato potrebbe dipendere
dalla fortuna di quell'estrazione: l'esperimento intero si ripete perciò
duemila volte, ogni volta con leve nuove, e si fa la media dei risultati.

Una strategia si giudica dalla percentuale di volte in cui, negli ultimi cento
tiri, sceglie la leva migliore. L'agente non saprà mai quale sia la leva
migliore, ma chi ha costruito l'esperimento lo sa, perché ha estratto lui i
valori: è questo il vantaggio di un banco di prova rispetto a una vera slot
machine. Si contano soltanto gli ultimi
cento tiri, e non tutti e mille, perché all'inizio gli errori sono inevitabili
e interessa che cosa l'agente ha imparato alla fine.

Questo punteggio, però, dice dove sei arrivato, e non quanti punti hai perso
per arrivarci. Due strategie che negli ultimi cento tiri scelgono la leva
migliore con la stessa frequenza possono aver perso lungo la strada quantità di
punti molto diverse, eppure il punteggio le giudica alla pari.

`````

`````{tab} Superiore

Il banco di prova è il *10-armed testbed*. Ha dieci leve, i cui valori veri
$q_*(a)$ sono estratti da una normale standard $\mathcal{N}(0,1)$; le
ricompense seguono $R_t \sim \mathcal{N}(q_*(A_t), 1)$, ogni esperimento dura
mille tiri, e tutto si ripete su duemila banchi indipendenti per mediare
l'effetto dell'estrazione. La misura riportata è la frequenza con cui si
sceglie l'azione ottima negli ultimi cento tiri. Descrive il comportamento
asintotico rispetto a quell'orizzonte, e non la ricompensa accumulata lungo il
percorso: due strategie con la stessa frequenza finale possono aver
sacrificato, per arrivarci, quantità di ricompensa molto diverse.

`````

Su questo banco l'agente avido sceglie la leva migliore solo nel 36,7% dei
casi, negli ultimi cento tiri e in media su tutti e duemila gli esperimenti.
Dopo mille tiri, quindi, sta ancora tirando la leva sbagliata quasi due volte
su tre.

La strategia $\varepsilon$-greedy, che tira una leva a caso una volta ogni
dieci e per il resto quella con la stima più alta, arriva all’80,2%. Il
parametro da scegliere è $\varepsilon$, la frequenza dei tiri a caso, e la
scelta dipende da quanto dura la partita. Su mille tiri, ad esempio, esplorare
una volta su cento invece che una su dieci porta al 59,1%: ventuno punti sotto
l’80,2%, ma ventidue sopra il 36,7% di chi non esplora mai. All'estremo
opposto, chi esplora a ogni tiro ($\varepsilon = 1$) non sfrutta mai le stime
raccolte, e con dieci leve sceglie la migliore una volta su dieci, come al
primo tiro.

Resta però un altro limite: quando esplora, $\varepsilon$-greedy sceglie a
caso, e tira quindi con la stessa probabilità la leva che potrebbe essere la
seconda migliore e quella che ha già dimostrato dieci volte di essere pessima.
Le tre idee che seguono distribuiscono l'esplorazione in modo più accorto.

## Tre modi di esplorare meglio di un dado

### Valori iniziali ottimisti

La modifica più piccola non tocca l'algoritmo: cambia soltanto il valore da cui
partono le stime, e in cambio richiede di tenere il passo fisso invece di
calcolare la media.

`````{tab} Elementare

Sul banco di prova le leve rendono in media attorno a zero. Prima ancora di
tirare, allora, scrivi sul quaderno che ogni leva vale $+5$: è una promessa che
nessuna leva può mantenere. Qualunque leva tiri, l'incasso è più basso di
quanto c'era scritto, quindi la sua stima scende sotto quelle delle leve non
ancora provate, e al tiro successivo ne scegli un'altra. Anche tirando sempre la
leva migliore secondo il quaderno finisci così per provarle tutte, senza
bisogno di un dado: [esplori perché resti sistematicamente deluso]{.pt-matita}.

Perché la delusione duri, però, il passo deve restare fisso: nell'esperimento
sul banco di prova vale un decimo. Se invece il passo è "uno diviso il numero
di tiri", cioè se la stima è la media di tutti i tiri, il primo tiro cancella
l'ottimismo: al primo tiro il passo vale uno, quindi la stima salta di colpo
sull'incasso appena visto, e la promessa scritta per quella leva sparisce.

Resta comunque l'ottimismo sulle altre nove leve, che ti obbliga a provarle
tutte: per questo anche con la media si arriva al 71,3%, quasi il
doppio del 36,7% dell'agente avido. Con il passo fisso si arriva all’86,6%,
cinquanta punti sopra l'agente avido; usando la media, di quei cinquanta punti
se ne perdono quindici, quasi un terzo.

`````

`````{tab} Superiore

Sul banco di prova vale $q_*(a) \sim \mathcal{N}(0,1)$. Se si inizializza
$Q_1(a) = +5$ per ogni $a$, qualunque azione si scelga la ricompensa osservata
delude in media di circa cinque unità; la stima corrispondente scende allora
sotto quelle delle azioni non ancora provate, e l’[agente, pur restando
strettamente greedy, percorre l'intero insieme delle azioni]{.pt-matita}.

Perché l'ottimismo sopravviva al primo tiro occorre però un passo costante. Con
la media campionaria si ha $Q_2 = Q_1 + \frac{1}{1}(R_1 - Q_1) = R_1$: la stima
coincide con la prima ricompensa osservata, e l'ottimismo su quella leva
scompare dopo un solo tiro. Resta l'ottimismo sulle altre nove, che impone
comunque di provarle tutte; per questo si arriva al 71,3% contro il 36,7%
dell'avido puro, coprendo circa il 69% del divario fra l'avido e l’86,6% che lo
stesso ottimismo raggiunge con il passo costante.

Poiché l'agente ottimista resta greedy, il termine di paragone corretto è
l'avido, e non $\varepsilon$-greedy. Rispetto a quest'ultimo, con la media
campionaria il risultato resta sotto l’80,2% ottenuto tirando una leva a caso
una volta ogni dieci, mentre con $\alpha = 0{,}1$ costante l'ottimismo si
consuma abbastanza lentamente da arrivare all’86,6%.

`````

L'ottimismo, però, si esaurisce: quando tutte le leve sono state provate
abbastanza, la spinta a esplorare scompare. Se le leve rendono sempre allo
stesso modo (in questo caso si dice che il problema è **stazionario**),
l'esplorazione iniziale basta. Se invece le leve cambiano comportamento nel
tempo, le stime accumulate perdono valore e bisognerebbe tornare a esplorare,
ma l'ottimismo iniziale, ormai consumato, non spinge più a farlo. Come
osservano Sutton e Barto, l'inizio del tempo capita una volta sola, e non
conviene farci troppo affidamento.

### UCB: esplorare in proporzione a quanto poco si sa

La sigla UCB sta per *upper confidence bound*, «limite superiore di
confidenza». Per ogni leva si calcola, in base alle prove raccolte, il valore
più alto che la sua media può ancora avere con buona confidenza, e si tira la
leva per cui questo limite è più alto.

`````{tab} Elementare

Il difetto di $\varepsilon$-greedy è che il dado sceglie senza guardare il
quaderno. Eppure sul quaderno le leve che non stai tirando non sono tutte
uguali: sulla pagina di una leva ci sono venti tiri, e la leva è chiaramente
mediocre; sulla pagina di un'altra c'è un tiro solo, e di quella leva non sai
niente. Le leve come la prima non meritano un altro tiro, quelle come la
seconda sì.

Su ogni pagina, allora, accanto alla stima scrivi un **bonus di ignoranza**:
[quanto più di rado hai tirato quella leva, tanto più il bonus è
alto]{.pt-matita}, e per una leva mai tirata è il più alto di tutti. Poi, senza
dadi, tiri la leva per cui la somma di stima e bonus è più alta. Grazie al
bonus, una leva mediocre ma poco provata può vincere il confronto; ogni volta
che la tiri, però, il bonus cala, finché la sua mediocrità non emerge e smetti
di sceglierla.

Il bonus cresce anche nei tiri in cui non tocchi quella leva, per il solo
passare del tempo. Una leva provata due volte in cento tiri e una provata due
volte in mille ti dicono di sé la stessa poca cosa, perché di entrambe hai
visto due incassi.

In mille tiri, però, hai consultato il quaderno dieci volte più spesso, e ogni
volta una leva soltanto sfortunata poteva sembrarti da scartare. Più occasioni
hai avuto di farti ingannare, più prove vuoi prima di abbandonare una leva: per
questo la leva provata due volte in mille riceve un bonus un po’ più grande.
Così una leva trascurata a lungo prima o poi torna a vincere il confronto.
Nessuna leva viene abbandonata per sempre, ma le peggiori vengono ricontrollate
sempre più di rado.

Sul solito banco di prova UCB sceglie la leva migliore l’85,9% delle volte,
quasi quanto l'ottimismo iniziale e nettamente più spesso di chi tira una leva
a caso una volta ogni dieci. Quanto debba essere alto il bonus, però, lo decidi
tu, e la scelta conta molto: con un bonus alto la metà, sullo stesso banco si
arriva al 93,1%. Un confronto fra strategie, quindi, vale solo se ciascuna è
stata regolata con la stessa cura.

Al punteggio sfugge quanto hai perso lungo la strada. Per misurarlo, a fine
partita confronta il tuo incasso con quello che avresti ottenuto sapendo fin
dal primo tiro quale fosse la leva migliore: la differenza è il **rimpianto**.
Il rimpianto non può essere zero, perché per sapere che una leva è scarsa
bisogna tirarla, e per esserne sicuri bisogna tirarla più di una volta.

Il rimpianto di UCB cresce sempre più lentamente: i primi cento tiri ne
producono gran parte, i cento successivi molto meno, e più la partita va avanti
più raramente UCB sbaglia. Chi tira una leva a caso una volta ogni dieci,
invece, perde per sempre la stessa quantità ogni cento tiri, e il suo rimpianto
cresce in linea retta: su una partita lunga la distanza fra le due strategie
diventa enorme.

Il ritmo di crescita non si può migliorare: nessuna strategia che debba
funzionare su qualunque fila di macchine fa crescere il rimpianto più
lentamente. Una strategia che
promette una crescita più lenta ha già deciso in anticipo quale leva tirare.
Tirare sempre la terza leva, ad esempio, non fa perdere niente quando la terza
è la migliore, e fa perdere moltissimo in tutti gli altri casi. Il ritmo di
UCB, dunque, è il migliore possibile, ma quanto perde si può ancora ridurre:
varianti che misurano l'ignoranza in modo più preciso perdono meno, pur con lo
stesso ritmo di crescita.

Tutto questo vale finché ha senso contare i tiri di ogni leva. Se le leve
cambiano comportamento mentre giochi, i conteggi accumulati dall'inizio
descrivono un mondo che non c'è più, e bisogna contare solo i tiri recenti o
dare meno peso a quelli lontani. Se invece al posto di dieci leve ci fossero
milioni di situazioni tutte diverse, la domanda «quante volte ho già provato
questa?» resterebbe senza risposta: nessuna situazione si presenterebbe due
volte, e il bonus, identico per tutte, non permetterebbe più di distinguerle.

`````

`````{tab} Superiore

L’**Upper Confidence Bound** sceglie

$$
A_t = \arg\max_{a} \left[\, Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \,\right],
$$

dove $N_t(a)$ è il numero di volte che $a$ è stata scelta prima di $t$, e
$c > 0$ regola il peso dell'incertezza; le azioni mai provate hanno la
precedenza su tutte le altre. Il termine $c\sqrt{\ln t / N_t(a)}$ è, a meno di
costanti, la semiampiezza di un intervallo di confidenza sulla media di $a$:
sotto la radice il numeratore $\ln t$ cresce con il tempo, il denominatore
$N_t(a)$ con il numero di volte che l'azione viene scelta.

La forma $\sqrt{\ln t / N_t(a)}$ non è arbitraria: discende dalla
{doc}`disuguaglianza di Hoeffding </Matematica/concentrazione>` applicata alla
media di $N_t(a)$ campioni, e il fattore $\ln t$ compensa la disuguaglianza
dell'unione su tutti i passi compiuti fino a quel momento. Ricordiamo che, per
$n$ ricompense indipendenti in $[0,1]$, con media vera $\mu$ e media campionaria
$\bar{X}_n$, la disuguaglianza dà
$\Pr(|\bar{X}_n - \mu| \ge u) \le 2e^{-2nu^2}$ per ogni scarto $u > 0$.

Il nome del metodo ne esprime il principio, l’**ottimismo di fronte
all'incertezza** (*optimism in the face of uncertainty*): [agire come se ogni
azione valesse il massimo compatibile con i dati raccolti, e lasciare che siano
i dati a smentire questa ipotesi]{.pt-matita}.

Il logaritmo nella formula ha una ragione precisa, che si vede definendo il
**rimpianto** (*regret*) in $T$ tiri:

$$
\mathcal{R}_T = T \max_a q_*(a) - \mathbb{E}\!\left[\sum_{t=1}^{T} R_t\right]
= \sum_{a} \Delta_a\, \mathbb{E}[N_{T+1}(a)],
\qquad \Delta_a = \max_b q_*(b) - q_*(a),
$$

dove $\mathcal{R}_T$, in calligrafico, è il rimpianto accumulato, $R_t$ resta
la ricompensa del singolo tiro, $\Delta_a$ è lo scarto fra la leva $a$ e la
migliore, e $N_{T+1}(a)$ indica quante volte la leva è stata tirata nei $T$
tiri. Un algoritmo si dice **consistente** se $\mathcal{R}_T = o(T^p)$ per ogni
$p > 0$ su tutte le istanze. La condizione esclude scorciatoie come tirare
sempre la stessa leva, strategia che vince quando quella leva è la migliore e
fallisce in tutti gli altri casi. Lai e Robbins {cite}`lai1985asymptotically`
dimostrano che ogni algoritmo consistente soddisfa

$$
\liminf_{T \to \infty} \frac{\mathcal{R}_T}{\ln T} \;\ge \sum_{a:\,\Delta_a > 0}
\frac{\Delta_a}{D_{\mathrm{KL}}(\nu_a \,\|\, \nu_{a^*})},
$$

dove $\nu_a$ è la distribuzione delle ricompense della leva $a$ e $a^*$ è la
leva migliore. Il teorema assume che le distribuzioni appartengano tutte a una
famiglia parametrica nota in anticipo, ad esempio che siano tutte di Bernoulli;
su una classe più ampia, come «qualunque distribuzione in $[0,1]$», il
denominatore e la costante cambiano. Un rimpianto almeno logaritmico è dunque
inevitabile, e la costante misura quanto è difficile distinguere ogni leva
dalla migliore.

Auer, Cesa-Bianchi e Fischer {cite}`auer2002finite` mostrano che UCB1, con
ricompense in $[0,1]$, garantisce a ogni $T$ finito

$$
\mathcal{R}_T \le 8 \sum_{a:\,\Delta_a > 0} \frac{\ln T}{\Delta_a}
+ \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a .
$$

L'ordine di crescita coincide con quello del limite inferiore, la costante no.
Poiché per ricompense in $\{0,1\}$ vale $D_{\mathrm{KL}} \ge 2\Delta_a^2$
(disuguaglianza di Pinsker), il limite inferiore assegna a ogni leva un peso al
più pari a $1/(2\Delta_a)$, mentre il termine $8/\Delta_a$ di UCB1 è più
grande. Varianti più raffinate arrivano invece al limite inferiore: KL-UCB
{cite}`garivier2011kl`, ad esempio, costruisce il limite di confidenza con la
divergenza di Kullback-Leibler invece che con la disuguaglianza di Hoeffding, e
per ricompense di Bernoulli raggiunge la costante di Lai e Robbins. La garanzia
di UCB1 assume inoltre ricompense limitate, un'ipotesi che il banco di prova
gaussiano a dieci leve, a rigore, non rispetta.

Per confronto, $\varepsilon$-greedy con $\varepsilon$ costante ha rimpianto
lineare in $T$, perché continua per sempre a sbagliare una frazione fissa delle
volte: la sua esplorazione non si spegne mai, mentre quella di UCB si riduce
con l'uso.

Sul banco di prova, con $c = 2$, UCB sceglie la leva migliore l’85,9% delle
volte. Si noti che quel $c=2$ non è la costante del teorema, ma la scelta
empirica di Sutton e Barto: UCB1, nella forma dimostrata da Auer e colleghi,
corrisponde a $c = \sqrt{2}$ per ricompense in $[0,1]$. Su questo banco,
inoltre, non è nemmeno il valore migliore, perché con $c = 1$ si arriva al
93,1%. Il parametro $c$ regola l'esplorazione e la frequenza finale ne dipende
molto: un confronto fra strategie diverse vale quindi solo se ciascuna è stata
regolata con la stessa cura.

Sul piano pratico, la formula presuppone un problema stazionario e un numero
limitato di azioni. Quando le leve cambiano nel tempo si usano varianti a
memoria corta, che contano solo i tiri recenti (una finestra scorrevole) o
danno meno peso a quelli vecchi (uno sconto), come quelle analizzate da
Garivier e Moulines {cite}`garivier2011upper`. Quando invece le ricompense
possono essere scelte da un avversario non si assume nessuna distribuzione, e
si usa EXP3 {cite}`auer2002nonstochastic`.

Infine, la formula non si può trasferire così com'è nel reinforcement learning
con approssimazione di funzione, dove il numero di volte in cui si è visto uno
stato non è ben definito. Le idee che ne prendono il posto sono descritte nella
sezione su {doc}`esplorazione e ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>`.

`````

### Il bandit a gradiente: preferenze, non valori

L'ultima strategia non stima quanto rende ogni leva. Per ogni leva tiene invece
una **preferenza**, cioè un numero da cui ricava la probabilità di tirarla, e
dopo ogni tiro sposta le preferenze lungo il gradiente della ricompensa attesa.
È la discesa del gradiente della {doc}`sezione su derivate e discesa del
gradiente </Matematica/analisi-ottimizzazione>` percorsa in salita, cioè lo
spostamento nella direzione in cui una quantità cresce più rapidamente. Qui la
quantità da far crescere è la ricompensa attesa, e le variabili da spostare
sono le preferenze.

Il procedimento non riguarda solo i bandit: è la forma più semplice dei metodi
che imparano direttamente la policy invece dei valori, e torna, con il nome di
**REINFORCE**, nella {doc}`sezione sul gradiente di policy
</DeepReinforcementLearning/policy-gradient>`.

`````{tab} Elementare

Le strategie viste finora stimano *quanto vale* ogni leva, e poi decidono.
Della stima, però, si può fare a meno: puoi imparare direttamente una
preferenza per ogni leva, cioè un numero che non prevede nessun guadagno e non
ha unità di misura, e poi tirare ogni leva tanto più spesso quanto più alta è
la sua preferenza.

Per passare dalle preferenze alle probabilità si confrontano le dieci
preferenze fra loro: ciascuna leva viene tirata tanto più spesso quanto più la
sua preferenza supera le altre. Conta quindi il distacco fra le preferenze, e
non la posizione in classifica.

Con dieci preferenze tutte uguali, ad esempio, si tira del tutto a caso, e ogni
leva esce una volta su dieci. Se una leva ha un punto di vantaggio su tutte le
altre, viene tirata quasi una volta su quattro; con due punti di vantaggio
quasi una volta su due, e con tre più di due volte su tre. Bastano quindi pochi
punti di distacco perché una leva si prenda quasi tutti i tiri.

Poiché contano soltanto i distacchi, alzare tutte le preferenze della stessa
quantità non cambia niente. Succede come in una classifica a punti: se si dà un
punto in più a tutti, l'ordine e i distacchi restano identici, e ogni leva
continua a essere tirata con la stessa frequenza di prima.

Anche la regola di aggiornamento è intuitiva: se la ricompensa appena incassata
è migliore della media di quelle ricevute finora, alzi la preferenza della leva
che hai tirato e abbassi quella di tutte le altre; se è peggiore, fai il
contrario.

Di quanto alzi la preferenza dipende da quanto spesso quella leva veniva già
tirata: se era la favorita la correzione è minima, se era una leva che non si
tirava quasi mai la correzione è grande. Ciò che la leva tirata guadagna lo
perdono le altre, ripartito fra loro in proporzione a quanto spesso venivano
tirate, e per questo la somma delle dieci preferenze resta sempre la stessa.

Il confronto con la media è la parte più importante della regola, e si chiama
**termine di riferimento** (in inglese *baseline*, il nome che si legge nel
codice). Senza termine di riferimento l'algoritmo confronta la ricompensa con
lo zero, che è un valore arbitrario. Se ad esempio tutte le leve rendono attorno
a mille, ogni tiro sembra un successo, e la preferenza della leva appena tirata
sale molto, qualunque sia il valore di quella leva.

In questo caso a decidere non è più quale leva rende di più, ma quale leva
capita di tirare; e poiché una leva la cui preferenza sale viene tirata più
spesso, il primo colpo di fortuna si rafforza da solo. In media le correzioni
vanno ancora nella direzione giusta, perché la differenza vera fra le leve
esiste ancora; ma è una differenza di qualche unità su un livello di mille, e
resta nascosta sotto oscillazioni enormi. Con il termine di riferimento,
invece, [conta non quanto hai incassato, ma quanto hai incassato rispetto al
solito]{.pt-matita}, e quel livello di mille scompare dal confronto.

Sul banco di prova il metodo delle preferenze sceglie la leva migliore l’84,1%
delle volte. Aggiungi ora quattro punti a tutte le ricompense (andrebbe bene
qualunque numero abbastanza grande rispetto alle differenze fra le leve, che su
questo banco sono dell'ordine dell'uno): il problema non cambia in nulla,
perché i distacchi fra le leve restano gli stessi. Eppure la differenza è
netta: con il termine di riferimento si resta all’83,8%; senza, si crolla al
48,5%.

`````

`````{tab} Superiore

Per ogni azione si mantiene una preferenza $H_t(a) \in \mathbb{R}$, e la policy
è una softmax sulle preferenze:

$$
\pi_t(a) = \Pr\{A_t = a\} = \frac{e^{H_t(a)}}{\sum_{b} e^{H_t(b)}} .
$$

Le preferenze non stimano alcuna grandezza, e contano soltanto le loro
differenze: aggiungere mille a tutte non cambia la policy. L'aggiornamento è
una salita stocastica lungo il gradiente della ricompensa attesa:

$$
\begin{aligned}
H_{t+1}(A_t) &= H_t(A_t) + \alpha\,\big(R_t - \bar{R}_t\big)\big(1 - \pi_t(A_t)\big),
\\
H_{t+1}(a) &= H_t(a) - \alpha\,\big(R_t - \bar{R}_t\big)\,\pi_t(a)
\;\; \forall a \neq A_t ,
\end{aligned}
$$

dove $\bar{R}_t$ è la media delle ricompense ottenute prima di $t$, detta
**baseline**; anche il codice del bandit a gradiente aggiorna la media soltanto
dopo averla usata.

Mostriamo in due passaggi che si tratta davvero di una salita lungo il
gradiente. La ricompensa attesa è
$J = \mathbb{E}[R_t] = \sum_x \pi_t(x)\, q_*(x)$, e la derivata della
softmax è

$$
\frac{\partial \pi_t(x)}{\partial H_t(a)}
= \pi_t(x)\,\big(\mathbb{1}[x=a] - \pi_t(a)\big).
$$

Poiché $\sum_x \pi_t(x)\big(\mathbb{1}[x=a] - \pi_t(a)\big) = 0$, a $q_*(x)$ si
può sottrarre qualunque $b$ che non dipenda dall'azione senza cambiare la
somma, e

$$
\frac{\partial J}{\partial H_t(a)}
= \sum_x \big(q_*(x) - b\big)\, \pi_t(x)\big(\mathbb{1}[x=a] - \pi_t(a)\big)
= \mathbb{E}\big[(R_t - b)\big(\mathbb{1}[A_t=a] - \pi_t(a)\big)\big],
$$

perché $\mathbb{E}[R_t \mid A_t = x] = q_*(x)$. In particolare, si scelga
$b = \bar{R}_t$, che dipende soltanto dalle ricompense precedenti e quindi non
da $A_t$: il termine dentro il valore atteso, moltiplicato per $\alpha$,
coincide con l'aggiornamento delle preferenze, che è dunque una stima non
distorta del gradiente di $J$ {cite}`sutton2018reinforcement`.

Lo schema è REINFORCE con baseline, il metodo della {doc}`sezione sul gradiente
di policy </DeepReinforcementLearning/policy-gradient>`, nel caso degenere di un
solo stato. La struttura è la stessa: una distribuzione parametrica sulle
azioni e un aggiornamento proporzionale allo scarto fra la ricompensa e un
riferimento. Nel gradiente di policy si scriverà
$\nabla_\theta \log \pi_\theta(a\mid s)\,\hat{A}_t$, con il vantaggio
$\hat{A}_t$ al posto di $R_t - \bar{R}_t$. Il cappello serve a non confondere
il vantaggio con l'azione $A_t$ che compare nell'aggiornamento delle
preferenze; nel capitolo di deep RL, dove questa ambiguità non c'è, si scriverà
$A_t$.

Lo stesso schema ritorna nell'actor-critic, l'architettura in cui una seconda
rete valuta le mosse scelte dalla prima: il suo *vantaggio* usa una baseline
che dipende dallo stato, e ha lo stesso scopo, cioè ridurre la varianza senza
cambiare il valore atteso del gradiente.

Il banco di prova conferma l'utilità della baseline. Con le ricompense
centrate in zero il metodo arriva all’84,1%. Se si traslano tutte le ricompense
di $+4$, cosa che non cambia in nulla la difficoltà del problema perché le
differenze fra le leve restano identiche, con la baseline si resta all’83,8%,
mentre senza si scende al 48,5%.

La derivazione ne dà la ragione: [qualunque $b$ produce lo stesso aggiornamento
atteso, cioè il gradiente, e ne cambia soltanto la varianza]{.pt-matita}. Senza
baseline ogni aggiornamento contiene il $+4$ comune a tutte le ricompense, che
in media si annulla ma, tiro per tiro, sposta le preferenze molto più della
differenza fra le leve; con la baseline, invece, $R_t - \bar{R}_t$ non risente
della traslazione.

`````

## Alla prova: duemila banchi da mille tiri

Le prime quattro strategie (l'avida, quella che esplora ogni tanto a caso,
l'ottimista e UCB) stanno in un unico programma, perché differiscono soltanto
in tre punti: come scelgono la leva, da quale valore partono le stime e quale
passo usano per aggiornarle. Tre di esse compaiono più di una volta, con
parametri diversi: quella che esplora a caso con due frequenze, l'ottimista con
i due tipi di passo, UCB con due valori del bonus.

```python
import numpy as np

K, PASSI, PROVE = 10, 1000, 2000     # 10 leve, 1000 tiri, 2000 banchi di prova

def prova(eps, q0=0.0, c=None, alpha=None):
    rng = np.random.default_rng(20260807)
    q_vero = rng.normal(0, 1, size=(PROVE, K))   # il valore vero di ogni leva
    ottima, righe = q_vero.argmax(axis=1), np.arange(PROVE)
    Q = np.full((PROVE, K), q0, dtype=float)     # le nostre stime
    N = np.zeros((PROVE, K))                     # quante volte ho tirato ogni leva
    centri = np.zeros(PASSI)
    for t in range(1, PASSI + 1):
        if c is None:
            a = Q.argmax(axis=1)
            caso = rng.random(PROVE) < eps       # ogni tanto, una leva a caso
            a = np.where(caso, rng.integers(0, K, PROVE), a)
        else:                                    # UCB: stima + incertezza
            bonus = np.where(N == 0, 1e6, c * np.sqrt(np.log(t) / np.maximum(N, 1e-9)))
            a = (Q + bonus).argmax(axis=1)
        r = rng.normal(q_vero[righe, a], 1.0)    # la ricompensa è rumorosa
        N[righe, a] += 1
        passo = alpha if alpha is not None else 1.0 / N[righe, a]  # o media
        Q[righe, a] += passo * (r - Q[righe, a])        # vecchia + passo * errore
        centri[t-1] = (a == ottima).mean()
    return 100 * centri[-100:].mean()

print(f"greedy                    {prova(eps=0.0):5.1f}%")
print(f"eps-greedy 0,01           {prova(eps=0.01):5.1f}%")
print(f"eps-greedy 0,1            {prova(eps=0.1):5.1f}%")
print(f"ottimista Q1=5, passo 0,1 {prova(eps=0.0, q0=5.0, alpha=0.1):5.1f}%")
print(f"ottimista Q1=5, media     {prova(eps=0.0, q0=5.0):5.1f}%")
print(f"UCB c=2                   {prova(eps=0.0, c=2.0):5.1f}%")
print(f"UCB c=1                   {prova(eps=0.0, c=1.0):5.1f}%")
```

```text
greedy                     36.7%
eps-greedy 0,01            59.1%
eps-greedy 0,1             80.2%
ottimista Q1=5, passo 0,1  86.6%
ottimista Q1=5, media      71.3%
UCB c=2                    85.9%
UCB c=1                    93.1%
```

Consideriamo il risultato di chi esplora una volta su cento. Dopo mille tiri è
al 59,1%, contro l’80,2% di chi esplora una volta su dieci, e sembra la scelta
peggiore; la sua frequenza, però, sta ancora salendo. Esplorando una volta su
cento impiega dieci volte più tempo a farsi un'idea di tutte le leve, ma alla
fine supera l'altro, che invece continuerà per sempre a sprecare un tiro su
dieci.

Per verificarlo ripetiamo l'esperimento sugli stessi duemila banchi con
trentamila tiri invece di mille, e seguiamo tiro per tiro la frequenza con cui
ciascuna delle due strategie sceglie la leva migliore. Il momento del sorpasso
si stabilisce sulla media mobile su trecento tiri, perché tiro per tiro le due
frequenze si incrociano più volte per puro caso.

```python
import numpy as np

K, PROVE, PASSI = 10, 2000, 30_000   # gli stessi banchi, trenta volte i tiri

def curva(eps):
    """Frequenza con cui si tira la leva migliore, tiro per tiro."""
    rng = np.random.default_rng(20260807)
    q_vero = rng.normal(0, 1, size=(PROVE, K))
    ottima, righe = q_vero.argmax(axis=1), np.arange(PROVE)
    Q, N = np.zeros((PROVE, K)), np.zeros((PROVE, K))
    frequenza = np.zeros(PASSI)
    for t in range(PASSI):
        caso = rng.random(PROVE) < eps
        a = np.where(caso, rng.integers(0, K, PROVE), Q.argmax(axis=1))
        r = rng.normal(q_vero[righe, a], 1.0)
        N[righe, a] += 1
        Q[righe, a] += (r - Q[righe, a]) / N[righe, a]   # media di tutti i tiri
        frequenza[t] = (a == ottima).mean()
    return frequenza

def liscia(f, finestra=300):
    """Media mobile: ogni punto è la media dei 300 tiri che finiscono lì."""
    return np.convolve(f, np.ones(finestra) / finestra, mode="valid")

raro, spesso = curva(0.01), curva(0.1)
sorpasso = np.flatnonzero(liscia(raro) > liscia(spesso))[0] + 300
print(f"ultimi 100 tiri su {PASSI}: eps 0,01 {100 * raro[-100:].mean():.1f}%, "
      f"eps 0,1 {100 * spesso[-100:].mean():.1f}%")
print(f"eps 0,01 supera eps 0,1 dal tiro {sorpasso}")
```

```text
ultimi 100 tiri su 30000: eps 0,01 91.6%, eps 0,1 89.0%
eps 0,01 supera eps 0,1 dal tiro 9227
```

Il sorpasso arriva dopo il novemillesimo tiro, e alla fine chi esplora una
volta su cento è al 91,6%, mentre chi esplora una volta su dieci è all’89,0%:
l'ordine delle due strategie si è invertito. [La classifica dipende dunque
dalla lunghezza della partita]{.pt-matita}, e in generale quanto esplorare si
decide in base all’**orizzonte**, cioè al numero di tiri che si hanno davanti,
e non guardando i primi mille.

Il bandit a gradiente ha una struttura diversa, e quindi un programma a parte,
che contiene anche la prova sulla baseline.

```python
import numpy as np

K, PASSI, PROVE = 10, 1000, 2000

def gradiente(alpha=0.1, baseline=True, shift=0.0):
    rng = np.random.default_rng(20260807)
    q_vero = rng.normal(shift, 1, size=(PROVE, K))
    ottima, righe = q_vero.argmax(axis=1), np.arange(PROVE)
    H = np.zeros((PROVE, K))          # le preferenze H(a), una per leva
    media_r, centri = np.zeros(PROVE), np.zeros(PASSI)
    for t in range(1, PASSI + 1):
        p = np.exp(H - H.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)                    # softmax
        a = (p.cumsum(axis=1) < rng.random((PROVE, 1))).sum(axis=1).clip(0, K-1)
        r = rng.normal(q_vero[righe, a], 1.0)
        scelta = np.zeros((PROVE, K)); scelta[righe, a] = 1.0
        base = media_r if baseline else 0.0                  # il termine di confronto
        H += alpha * (r - base)[:, None] * (scelta - p)      # sali sul gradiente
        media_r += (r - media_r) / t
        centri[t-1] = (a == ottima).mean()
    return 100 * centri[-100:].mean()

print(f"gradiente, ricompense centrate su 0   {gradiente():5.1f}%")
print(f"gradiente, ricompense centrate su +4  {gradiente(shift=4.0):5.1f}%")
print(f"  ... senza baseline                  {gradiente(shift=4.0, baseline=False):5.1f}%")
```

```text
gradiente, ricompense centrate su 0    84.1%
gradiente, ricompense centrate su +4   83.8%
  ... senza baseline                   48.5%
```

## Tirare a sorte da quello che si crede: il Thompson sampling

Finora ogni leva era riassunta da un solo numero: una stima di quanto rende,
con accanto un bonus, oppure al suo posto una preferenza. Il metodo proposto da
Thompson nel 1933 cambia proprio questo punto. Al posto del numero, per ogni
leva c'è una distribuzione di probabilità sul suo valore, che le prove
aggiornano: è la distribuzione a posteriori, o posteriore, della {doc}`sezione
su probabilità e statistica </Matematica/probabilita-statistica>`. A ogni tiro
si estrae a caso un valore da ciascuna distribuzione, e si tira la leva il cui
valore estratto è più alto. L'esplorazione nasce
così dall'incertezza descritta dalla posteriore, senza un parametro di
esplorazione da regolare; al suo posto c'è la scelta della distribuzione di
partenza.

`````{tab} Elementare

Sul quaderno, al posto della riga con la stima, ogni pagina tiene ora tutti i
valori che è ancora possibile attribuire a quella leva: un ventaglio. Di una
leva mai tirata puoi credere quasi tutto, che sia ottima o pessima, e il suo
ventaglio è largo. Dopo dieci tiri il ventaglio si è spostato attorno ai valori
che hai visto e si è ristretto; dopo mille è quasi un punto.

A ogni tiro il ventaglio si aggiorna sempre nello stesso modo: il centro si
sposta verso l'incasso appena visto, e i bordi si avvicinano. Di quanto si
sposti il centro dipende da quanti tiri hai già segnato su quella pagina, e il
ventaglio di partenza conta come un certo numero di **tiri finti**. Su questo
banco, ad esempio, il ventaglio di partenza giusto è largo quanto la
dispersione dei valori veri che il banco estrae per le leve, e vale un tiro
finto. Il primo tiro
vero sposta quindi il centro a metà strada verso l'incasso, il decimo di un
undicesimo di strada, il millesimo quasi di niente.

Prima di ogni tiro peschi a occhi chiusi un valore da ciascun ventaglio, come
se scommettessi su una delle versioni del mondo ancora possibili, e tiri la
leva il cui valore pescato è il più alto. I valori vicini al centro escono
spesso, quelli sui bordi di rado.

In questo modo l'esplorazione avviene senza che nessuno debba deciderla. Una
leva di cui sai poco ha il ventaglio largo, quindi ogni tanto le esce un valore
alto e la tiri; una leva mediocre provata cento volte ha il ventaglio stretto
attorno a un valore basso, e un valore alto non le esce quasi più. Non c'è un
dado da regolare, come in $\varepsilon$-greedy, né un bonus da scegliere a mano,
come in UCB: [è la larghezza del ventaglio a decidere quanto esplorare, e il
ventaglio si stringe man mano che le prove si accumulano]{.pt-matita}.

È il dado truccato del 1933, visto da vicino: ogni leva vince la pesca, e
quindi viene tirata, con la stessa probabilità con cui, secondo ciò che credi
in quel momento, è la migliore. La leva che sta dando risultati peggiori non
viene mai abbandonata del tutto, e la sua quota di tiri cala esattamente nella
misura in cui le prove la smentiscono. L'uguaglianza vale però finché ciò che
credi di ogni leva non dipende dalle altre: quando i tiri di una leva dicono
qualcosa anche sulle altre, si perde.

Sul solito banco di prova il metodo sceglie la leva migliore il 91,8% delle
volte: più dell’86,6% dell'ottimismo iniziale e dell’85,9% di UCB con il bonus
più alto, meno del 93,1% che UCB raggiunge con il bonus dimezzato. Il suo
rimpianto cresce con lo stesso ritmo di quello di UCB, il più lento possibile.
Due rimpianti con lo stesso ritmo, però, possono crescere di quantità diverse,
come due tassametri che scattano alle stesse distanze ma a ogni scatto
aggiungono importi diversi.

Anche per l'importo esiste un minimo sotto cui nessuna strategia può scendere:
la versione di UCB che hai visto resta sopra quel minimo, mentre il sorteggio
di Thompson lo raggiunge. Lo si è dimostrato per il caso in cui ogni tiro
finisce con un sì o con un no, cioè per il caso della sperimentazione clinica
da cui tutto è partito. Sul banco delle dieci leve, dove gli incassi sono numeri
qualsiasi, il 91,8% resta una misura, e non l'illustrazione di un teorema.

Il metodo, però, chiede due cose: prima di aver visto qualunque tiro devi
stabilire quanto è largo il ventaglio di partenza, e devi sapere quanto varia
l'incasso di un singolo tiro (qui lo sai, perché è il banco di prova a
dichiararlo). Partire vaghi pesa pochissimo: un ventaglio cinque volte più
largo del giusto porta al 91,6%, cioè allo stesso risultato, perché vale meno
di un tiro finto e il primo tiro vero pesa già molto più del ventaglio.

Partire convinti, invece, penalizza, perché il peso della convinzione cresce
con il quadrato di quanto il ventaglio è troppo stretto: un ventaglio si
stringe lentamente, e per dimezzarne la larghezza servono quattro volte i
tiri, per renderlo dieci volte più stretto ne servono cento. Un ventaglio
dieci volte più stretto del giusto, centrato sullo zero, vale quindi cento
tiri finti, tutti con incasso zero, e per smentirli ne servono altrettanti
veri. Si scende al 75,2%: più di sedici punti persi per una convinzione che
nessuno aveva verificato.

Spostare in alto il centro del ventaglio peggiora ancora le cose. Sembra il
trucco dei valori iniziali ottimisti, che promettevano $+5$ da ogni leva, ma in
quel caso l'ottimismo si consumava in pochi tiri; cento tiri finti che dicono
tutti $+5$, invece, si consumano lentamente, perché dopo cento tiri veri della
stessa leva pesano ancora quanto loro. Un ventaglio stretto attorno a $+5$
porta sotto il 30%, peggio dell'agente avido.

Anche sbagliare quanto varia l'incasso di un tiro ha conseguenze, e in tutti e
due i sensi. Se credi che vari meno del vero, ogni incasso sposta il ventaglio
più del dovuto e lo stringe troppo presto, magari attorno alla leva sbagliata.
Se credi che vari di più, il ventaglio si stringe lo stesso, ma più
lentamente, e sulle leve peggiori usi più tiri del necessario prima di
abbandonarle.

Resta infine il limite di ogni quaderno: se le leve cambiano comportamento
mentre giochi, un ventaglio già stretto attorno al mondo di prima non si riapre
da solo, e bisogna fargli dimenticare le prove vecchie.

`````

`````{tab} Superiore

Su ciascun valore $q_*(a)$ si pone una distribuzione a priori, che si aggiorna
con le ricompense osservate; a ogni istante $t$ si ottiene così una posteriore
$P^{(a)}_t$, che descrive ciò che si crede di $q_*(a)$ date le prove raccolte
fino a $t$. La regola di scelta è

$$
A_t = \arg\max_{a} \; \tilde{q}_t(a),
\qquad \tilde{q}_t(a) \sim P^{(a)}_t
\;\; \text{indipendentemente per ogni } a,
$$

dove $\tilde{q}_t(a)$ è un singolo campione estratto dalla posteriore del
braccio $a$. La letteratura lo indica con $\theta_a$, simbolo che qui si evita
perché $\theta$ indica già i parametri di una policy. Si estrae quindi un
campione per braccio, e si sceglie il braccio con il campione più alto. La
probabilità che in questo modo venga scelto $a$ coincide con la probabilità a
posteriori che $a$ sia il braccio ottimo, e per questo il metodo si chiama
anche *probability matching*: la frequenza con cui si sceglie un'azione segue
la probabilità che sia la migliore.

L'uguaglianza richiede però un'ipotesi, che è anche la prima a venire meno nei
problemi più generali: la posteriore congiunta deve fattorizzarsi sui bracci.
Qui l'ipotesi vale, perché il priore è indipendente e i tiri di un braccio non
dicono niente sugli altri. Con bracci correlati, come nel bandit contestuale,
campionare braccio per braccio smette di coincidere con la probabilità di
essere il migliore.

Sul banco di prova gaussiano le ricompense seguono
$R_t \sim \mathcal{N}(q_*(a), \sigma^2)$, con $\sigma^2 = 1$ nota, e la
distribuzione coniugata è di nuovo una gaussiana. Con priore
$\mathcal{N}(0, \sigma_0^2)$, e con $N_t(a)$ e $Q_t(a)$ il conteggio e la media
campionaria usati fin qui, la posteriore del braccio $a$ è

$$
\mathcal{N}\!\left(
\frac{N_t(a)\,Q_t(a)/\sigma^2}{1/\sigma_0^2 + N_t(a)/\sigma^2},\;
\frac{1}{1/\sigma_0^2 + N_t(a)/\sigma^2}\right),
$$

dove $1/\sigma_0^2 + N_t(a)/\sigma^2$ è la precisione, cioè l'inverso della
varianza. Letta in questo modo, la formula mostra che il priore equivale a
$\sigma^2/\sigma_0^2$ osservazioni fittizie, e che ogni tiro vero ne aggiunge
una. Con $\sigma = 1$ e $\sigma_0 = 0{,}1$, ad esempio, le osservazioni
fittizie sono cento, e valgono tutte quanto la media del priore. Per questo un
priore stretto frena l'aggiornamento, e tiene la media a posteriori vicina al
punto in cui il priore era centrato.

Per ricompense in $\{0,1\}$ la coniugata è la Beta: con priore uniforme, dopo
$s$ successi e $f$ fallimenti la posteriore è $\mathrm{Beta}(1+s,\, 1+f)$. È il
caso della sperimentazione clinica del 1933 e del test A/B.

[L'esplorazione si spegne perché la varianza a posteriori va a zero come
$1/N_t(a)$]{.pt-matita}: i campioni si concentrano attorno alla media, e le
azioni chiaramente peggiori smettono di produrre il campione più alto.

Si noti che il denominatore è $N_t(a)$, e non $t$. Un braccio subottimo viene
tirato $\Theta(\ln t)$ volte, come mostrano le analisi sulle garanzie del
metodo; la sua varianza a posteriori cala quindi come $1/\ln t$, cioè
lentamente, e per questo il campionamento gli lascia ogni tanto la possibilità
di vincere, sempre più di rado ma senza scartarlo mai del tutto. Non c'è alcun
iperparametro di esplorazione, né l’$\varepsilon$ né il $c$ di UCB: al loro
posto c'è la scelta del modello.

Chapelle e Li {cite}`chapelle2011empirical` riportano il metodo all'attenzione
mostrando che su dati reali è competitivo con UCB, e osservano che fino ad
allora era rimasto sorprendentemente poco popolare in letteratura.

Per le garanzie teoriche il metodo ha dovuto attendere ottant'anni: la prima
analisi con rimpianto logaritmico in tempo finito è di Agrawal e Goyal
{cite}`agrawal2012analysis`. Kaufmann, Korda e Munos
{cite}`kaufmann2012thompson` chiudono poi la questione per le ricompense di
Bernoulli, dimostrando che il rimpianto raggiunge asintoticamente la costante
del limite inferiore di Lai e Robbins, che UCB1 avvicina senza raggiungerla.
Rispetto a UCB1, quindi, l'ordine di crescita è lo stesso, ma la costante è
migliore. Il banco delle dieci leve è però gaussiano, e per quel caso la
garanzia si trova in altri lavori e richiede un priore diverso: il 91,8% è una
misura, non l'illustrazione di un teorema.

Il vantaggio del metodo viene dal modello probabilistico, ed è nel modello che
può anche fallire: la garanzia riguarda il modello, e non il mondo. Un
priore troppo largo penalizza pochissimo, perché vale $\sigma^2/\sigma_0^2$
osservazioni fittizie, cioè $1/25$ con $\sigma_0 = 5$, e il primo tiro vero
pesa già molto più del priore. Sul banco di prova la frequenza resta infatti al
91,6%, contro il 91,8% del priore giusto, una differenza minore di quella che
si osserva cambiando seme.

Un priore troppo stretto, invece, produce una posteriore concentrata attorno al
valore sbagliato, e il campionamento smette di esplorare quando dovrebbe
continuare. Spostarne la media verso l'alto aggrava il difetto invece di
correggerlo: le cento osservazioni fittizie di un priore
$\mathcal{N}(5,\,0{,}1^2)$ pesano ancora $100/(100+N_t(a))$ dopo $N_t(a)$ tiri
veri, cioè la metà dopo cento tiri. Il peso dei valori iniziali ottimisti con
passo costante, invece, decade come $(1-\alpha)^n$, e scende a $0{,}35$ dopo
dieci tiri con $\alpha = 0{,}1$. Su questo banco quel priore porta la
frequenza sotto quella dell'agente avido.

Anche una $\sigma$ sbagliata è dannosa, e in entrambi i versi. Crederla più
piccola del vero fa pesare troppo ogni singola ricompensa, e porta a
concentrarsi presto su una leva, magari quella sbagliata. Crederla più grande
non tiene la posteriore larga per sempre, perché la sua varianza cala comunque
come $\hat{\sigma}^2/N_t(a)$, dove $\hat{\sigma}$ è il valore creduto, e tende
a zero: la posteriore si stringe soltanto più lentamente, e il campionamento
usa sulle leve peggiori più tiri del necessario prima di abbandonarle.

Infine, tutto questo presuppone un problema stazionario: se i bracci cambiano
comportamento, la posteriore accumulata descrive un mondo che non esiste più, e
occorre farle dimenticare le osservazioni vecchie.

`````

Per ogni leva il codice conserva gli stessi due numeri che servono alla media
campionaria, cioè quante volte la leva è stata tirata e quanto ha reso in
tutto, e da questi ricava a ogni tiro il centro e la larghezza della
posteriore, che su questo banco è una gaussiana. Mantenere la posteriore,
quindi, non richiede più memoria che mantenere una stima.

Il parametro `larghezza` è la deviazione standard $\sigma_0$ del priore, cioè
della distribuzione di partenza, e il valore giusto per questo banco è $1$,
perché il banco estrae i valori veri delle leve con questa deviazione standard;
`centro0` è la media del priore. Ogni caso viene eseguito con tre semi, cioè
con tre diverse estrazioni del banco e del rumore dei tiri, perché una
differenza più piccola dell'oscillazione che si ottiene cambiando seme non
distingue davvero due casi.

```python
import numpy as np

K, PASSI, PROVE = 10, 1000, 2000     # le stesse 10 leve e gli stessi 2000 banchi

def thompson(larghezza, seme, centro0=0.0):
    """Priore N(centro0, larghezza**2) per leva; tiri con rumore sigma = 1."""
    rng = np.random.default_rng(seme)
    q_vero = rng.normal(0, 1, size=(PROVE, K))
    ottima, righe = q_vero.argmax(axis=1), np.arange(PROVE)
    somme = np.zeros((PROVE, K))      # quanto ha reso in tutto ogni leva
    N = np.zeros((PROVE, K))          # quante volte l'ho tirata
    centri = np.zeros(PASSI)
    for t in range(PASSI):
        peso = 1 / larghezza**2 + N   # i tiri veri, più quelli finti del priore
        centro = (centro0 / larghezza**2 + somme) / peso
        ampiezza = 1 / np.sqrt(peso)
        a = rng.normal(centro, ampiezza).argmax(axis=1)   # un sorteggio per leva
        r = rng.normal(q_vero[righe, a], 1.0)
        N[righe, a] += 1
        somme[righe, a] += r
        centri[t] = (a == ottima).mean()
    return 100 * centri[-100:].mean()

casi = [("giusto (1)", 1.0, 0.0), ("vago (5)", 5.0, 0.0),
        ("convinto (0,1)", 0.1, 0.0), ("convinto in +5", 0.1, 5.0)]
for nome, larghezza, centro0 in casi:
    esiti = [thompson(larghezza, seme, centro0) for seme in (20260807, 1, 2)]
    print(f"priore {nome:15} " + "  ".join(f"{e:.1f}%" for e in esiti))
```

```text
priore giusto (1)      91.8%  91.9%  91.1%
priore vago (5)        91.6%  91.9%  91.0%
priore convinto (0,1)  75.2%  74.0%  73.3%
priore convinto in +5  27.9%  28.0%  27.6%
```

Le prime due righe si sovrappongono: fra il priore giusto e quello cinque volte
troppo largo ci sono al massimo due decimi di punto, mentre ciascuno dei due si
sposta di sette decimi o più solo cambiando seme. Fra i due priori, quindi, non
c'è niente da scegliere.

La terza riga sta molto più in basso, con i tre semi vicini fra loro e lontani
da tutto il resto. Un priore dieci volte più stretto del vero,
$\sigma_0 = 0{,}1$, vale $(\sigma/\sigma_0)^2 = 100$ osservazioni fittizie
centrate in zero, e fa perdere fra i sedici e i diciotto punti, perché per
smentire cento osservazioni fittizie ne servono altrettante vere. La quarta
riga è lo stesso priore stretto spostato a $+5$, cioè cento osservazioni
fittizie che promettono a ogni leva più di quanto qualunque leva renda: la
frequenza scende sotto il 30%, peggio dell'agente avido.

## Dove si incontrano davvero

I bandit si usano quando si deve scegliere molte volte fra alternative
dall'esito incerto, e nessuna scelta cambia la situazione in cui si farà la
successiva. In questi casi i bracci sono le versioni di una pagina, gli
annunci, gli oggetti di un catalogo o le combinazioni di iperparametri di un
modello.

**Test A/B, e il loro superamento.** Un test A/B è la prova che si esegue
quando si hanno due versioni di una pagina, di un annuncio o di un prezzo e si
vuole sapere quale rende di più: la prima versione si mostra a metà dei
visitatori e la seconda all'altra metà, fino alla fine dell'esperimento. È la
sperimentazione clinica di Thompson, con gli stessi costi: finché il test dura,
metà dei visitatori vede la versione peggiore.

Un test adattivo, invece, sposta via via i visitatori verso la versione che sta
vincendo, e il *Thompson sampling* è uno dei metodi con cui lo si fa: in questo
modo si risparmia il denaro che sarebbe finito sulla versione perdente. In
cambio diventa più difficile trarre le conclusioni alla fine, perché le due
versioni non sono state mostrate allo stesso numero di persone né negli stessi
giorni, mentre i calcoli statistici abituali presuppongono di sì.

**Esplorazione nei sistemi di raccomandazione.** I programmi che suggeriscono
che cosa guardare, leggere o comprare lavorano su un catalogo che si arricchisce
continuamente di oggetti nuovi, di cui nessuno sa ancora nulla. Mostrarli vuol
dire esplorare, e non mostrarli mai garantisce che nessuno saprà mai se erano
buoni. È il problema che la {doc}`sezione sul filtraggio collaborativo
</SistemiRaccomandazione/filtraggio-collaborativo>` chiamerà partenza a freddo.
In quella sezione la domanda sarà come descrivere un oggetto di cui non si sa
niente; per un bandit, invece, la domanda è che cosa conviene fare finché non
se ne sa niente.

**Scegliere gli iperparametri di un modello.** Prima di addestrare un modello
di machine learning bisogna sceglierne gli iperparametri, ad esempio quanto
deve essere grande e quanto in fretta deve imparare. Le combinazioni possibili
sono decine, e provarle tutte fino in fondo richiederebbe giorni; per questo si
prova ciascuna per poco tempo e si insiste su quelle più promettenti. Descritto
così, il problema è un bandit: ogni combinazione è una leva, e provarla per
poco tempo è un tiro. È ciò che fanno il *successive halving* («dimezzamento
successivo») e Hyperband, che è costruito sul primo; entrambi sono descritti
per esteso nella {doc}`sezione sugli iperparametri
</MachineLearning/iperparametri>`.

Rispetto alla slot machine del casinò c'è però una differenza, da cui prende il
nome questa variante, la **best-arm identification**: qui non interessa
ottenere molto lungo la strada, perché i tiri sono soltanto il costo della
ricerca, e conta solo individuare alla fine quale fosse la leva migliore.

Fra il bandit e il reinforcement learning completo c'è un gradino intermedio,
il **bandit contestuale**: prima di scegliere si osserva una descrizione della
situazione (chi è l'utente, che ora è, da quale pagina arriva), e la leva
migliore dipende da questa descrizione. C'è quindi uno stato, ma le azioni non
lo influenzano: il contesto successivo dipende dal mondo, e non da ciò che
l'agente ha fatto. È il caso dei suggerimenti di notizie su cui Li e colleghi
misero alla prova LinUCB, una versione di UCB che stima il valore di ogni leva
a partire dal contesto {cite}`li2010contextual`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un bandito a più braccia è il problema di decisione più semplice: una fila di
  leve, una situazione che non cambia mai, e il solo dilemma fra tirare la leva
  che finora ha reso di più e provarne un'altra per sapere quanto rende.
- Le stime sul quaderno si aggiornano sempre allo stesso modo: *stima nuova =
  stima vecchia + passo per la sorpresa*. Se il passo è uno diviso il numero di
  tiri, si ottiene la media di tutti i tiri; se il passo resta fisso, contano di
  più i tiri recenti, e così si seguono le leve che cambiano comportamento nel
  tempo.
- Chi tira sempre la leva con la stima più alta si chiude in una convinzione
  che non ha mai verificato: sul banco di prova sceglie la leva migliore solo
  nel 36,7% dei casi. Tirare una leva a caso una volta ogni dieci porta
  all’80,2%, ma è un'esplorazione cieca, che spreca tiri sulle leve già
  scartate. Quanto spesso esplorare si decide guardando quanti tiri si hanno
  davanti: chi esplora di rado impara più lentamente, ma su una partita
  abbastanza lunga finisce davanti a chi esplora spesso.
- Per esplorare meglio si può partire da stime troppo generose, così che ogni
  leva deluda e l'agente le provi tutte; funziona tenendo il passo fisso, ma si
  esaurisce, e non serve se il mondo cambia. In alternativa si può aggiungere a
  ogni stima un bonus di ignoranza, tanto più grande quanto meno si è provata
  quella leva, e la sua grandezza va decisa con cura.
- Si può anche non stimare nulla e imparare direttamente delle preferenze,
  alzando quella della leva appena tirata se ha reso più del solito e
  abbassandola se ha reso meno. Il confronto "rispetto al solito" è
  essenziale: senza di esso, se si aggiungono quattro punti a tutte le
  ricompense, il metodo crolla dall’84,1% al 48,5%.
- Il *Thompson sampling* del 1933 tiene per ogni leva il ventaglio dei valori
  ancora credibili, pesca un valore da ciascun ventaglio e tira la leva il cui
  valore è uscito più alto. Il ventaglio si stringe man mano che arrivano le
  prove, e con esso si riduce l'esplorazione, senza un bonus da regolare
  (91,8%). In cambio bisogna stabilire in anticipo quanto è largo il ventaglio
  di partenza, che vale come un certo numero di tiri finti: partire vaghi non
  danneggia, partire convinti penalizza (75,2%), e partire convinti che tutte
  le leve siano ottime penalizza ancora di più.
- I bandit si incontrano nei test A/B che spostano i visitatori verso la
  versione che sta vincendo, nella scelta degli oggetti nuovi da mostrare in un
  catalogo e nella regolazione delle impostazioni di un modello. Il gradino
  successivo è il caso in cui prima di scegliere si osserva la situazione, che
  però le proprie scelte non cambiano.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un bandit a più braccia è un problema di decisione senza stato, con $k$
  azioni, ricompense rumorose e il solo dilemma fra esplorare e sfruttare;
  equivale a un MDP con un solo stato.
- Le stime si aggiornano con *stima $\leftarrow$ stima $+$ passo $\cdot$
  errore*: con passo $1/n$ si ottiene la media, con passo costante una media
  pesata sul recente, adatta ai problemi non stazionari. Le condizioni di
  Robbins-Monro ($\sum \alpha_n = \infty$, $\sum \alpha_n^2 < \infty$)
  garantiscono la convergenza, e sono sufficienti ma non necessarie; torneranno
  nella convergenza del Q-learning.
- L'agente avido si chiude in una convinzione mai verificata (36,7% di scelte
  ottime sul banco di prova standard). La strategia $\varepsilon$-greedy
  attenua il problema con una riga di codice (80,2%), ma esplora a caso, ha
  rimpianto lineare, e il suo $\varepsilon$ va scelto in base all'orizzonte:
  con $0{,}01$ il sorpasso su $0{,}1$ arriva dopo il novemillesimo tiro.
- I valori iniziali ottimisti (86,6% con passo fisso, 71,3% con la media
  campionaria, contro il 36,7% dell'avido puro) producono esplorazione senza
  meccanismi aggiuntivi, ma si esauriscono e non servono nei problemi non
  stazionari. UCB (85,9% con $c=2$, 93,1% con $c=1$: il parametro va regolato)
  esplora di più le leve di cui sa di meno, e il suo rimpianto cresce con il
  ritmo più lento possibile per una strategia che debba funzionare su
  qualunque insieme di leve (Lai e Robbins).
- Il bandit a gradiente impara preferenze invece di valori, ed è REINFORCE con
  baseline nel caso di un solo stato. La baseline non cambia l'aggiornamento
  atteso e ne riduce la varianza: se si traslano le ricompense di $+4$, senza
  baseline si passa dall’84,1% al 48,5%.
- Il Thompson sampling tiene una posteriore su ogni $q_*(a)$, ne estrae un
  campione per braccio e sceglie l’$\arg\max$: la frequenza di scelta segue così
  la probabilità a posteriori di essere il braccio ottimo (*probability
  matching*), e l'esplorazione si spegne perché la varianza a posteriori va a
  zero, senza alcun $\varepsilon$ né $c$ da regolare. Le coniugate sono la
  gaussiana sul banco di prova e la Beta per ricompense in $\{0,1\}$. Sul banco
  di prova arriva al 91,8%. Per ricompense di Bernoulli il suo rimpianto
  raggiunge asintoticamente la costante del limite di Lai e Robbins, che UCB1
  si limita ad avvicinare; il banco di prova è però gaussiano, e lì il 91,8% è
  una misura. Il limite è che la garanzia riguarda il modello: un priore
  troppo stretto smette di esplorare quando dovrebbe continuare (75,2%), e
  spostarlo in alto peggiora le cose (sotto il 30%); una $\sigma$ creduta
  troppo grande esplora più a lungo del necessario; e la posteriore accumulata
  presuppone un problema stazionario.
- I bandit si incontrano nei test A/B adattivi, nell'esplorazione dei sistemi
  di raccomandazione e nella ricerca di iperparametri (Hyperband è un caso di
  *best-arm identification*). Il gradino successivo è il bandit contestuale, in
  cui c'è uno stato ma le azioni non lo cambiano.
```

`````
