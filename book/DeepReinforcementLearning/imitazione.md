---
titolo_ricerca: "Imitation learning: clonazione comportamentale"
descrizione: "Come un agente impara copiando un maestro: la clonazione è
  apprendimento supervisionato, ma gli errori si accumulano appena si esce dai
  casi mostrati."
---
# Imparare guardando: imitazione e clonazione comportamentale

Nel 1989, alla Carnegie Mellon, un furgone attrezzato percorreva le strade
intorno al campus guidato da una rete neurale molto piccola, con un solo strato
nascosto fra l'ingresso e l'uscita. La rete si chiamava **ALVINN**: riceveva
l'immagine di una telecamera e la lettura di un telemetro laser (uno strumento
che misura la distanza degli oggetti), e restituiva l'angolo di sterzata
{cite}`pomerleau1989alvinn`. ALVINN non aveva imparato per tentativi ed errori,
un modo di procedere che su una strada vera sarebbe stato imprudente: era stato
addestrato a riprodurre, per ogni immagine di strada, l'angolo di sterzata
corretto. Gli si mostrava la risposta giusta e lo si correggeva finché non la
indovinava. È il modo di imparare più comune di tutti, e si chiama
apprendimento supervisionato.

Un dettaglio di quella storia sembra un'inezia e contiene invece l'intero
problema, emerso vent'anni prima che qualcuno lo formalizzasse. Nel lavoro del
1989 ALVINN imparava da immagini simulate. Quando, due anni dopo, Pomerleau
passò alle registrazioni di un guidatore vero, incontrò un ostacolo: un
guidatore bravo non esce mai dalla corsia, e quindi nelle sue registrazioni
mancano i fotogrammi che mostrano come si raddrizza un'auto storta. Pomerleau
dovette crearli a mano: deformava le immagini
registrate per ottenerne altre, come se fossero state riprese con l'auto un po’
fuori centro {cite}`pomerleau1991efficient`. Quel lavoro in più, che poteva
sembrare un capriccio, fu la sola cosa che tenne il furgone in carreggiata.

Negli algoritmi di reinforcement learning, dal Q-learning al gradiente di
policy, l'agente impara da una ricompensa, e la ricompensa è la parte
difficile: scriverne una per una guida sicura o per una risposta utile è un
problema aperto. [Se però qualcuno sa già svolgere il compito, quel problema si
può aggirare]{.pt-matita}: invece di chiedergli di scrivere una funzione di
ricompensa, gli si chiede di mostrare come si fa. L'imitazione è l'idea più
ovvia di tutte, e proprio per questo bisogna capire perché non basta.

## Clonare un comportamento è apprendimento supervisionato

`````{tab} Elementare

Si registra un esperto mentre lavora e si annota, momento per momento, che cosa
vedeva e che cosa ha fatto. Il risultato è un elenco di coppie del tipo «in
questa situazione, questa mossa». A questo punto il problema di reinforcement
learning è sparito, e [al suo posto c'è un normale problema di apprendimento
supervisionato]{.pt-matita}: l'ingresso è la situazione, e l'uscita da
indovinare è la scelta dell'esperto.

Chi impara viene messo davanti a una situazione dell'elenco e propone la sua
azione. Si misura di quanto ha mancato l'azione dell'esperto e lo si corregge un
poco, in modo che la volta successiva ci vada più vicino. Poi si passa alla
situazione seguente e a tutte le altre, ripetendo l'elenco molte volte, finché
lo scarto medio non è quasi zero. L'azione può essere una scelta fra poche
possibilità (frenare, sterzare, tirare dritto) oppure un numero da regolare (di
quanti gradi girare il volante): cambia soltanto il modo di misurare lo scarto,
mentre il procedimento resta lo stesso.

Questo metodo si chiama **clonazione comportamentale** (*behavioral cloning*).
È molto semplice, e l'abbiamo già incontrato due volte, entrambe nella
{doc}`sezione sulla ricerca ad albero <mcts-alphago>`. Nel caso di AlphaGo
compariva ancora senza nome: la prima versione del programma, prima di giocare
contro sé stessa, aveva imparato a proporre mosse guardando centosessantamila
partite di giocatori forti. Nel caso degli assistenti conversazionali, invece,
il nome era già stato fatto: prima della fase a rinforzo, a un assistente si
fanno leggere risposte scritte da persone, e gli si insegna a scriverne di
simili.

La clonazione comportamentale ha pregi importanti. Prima di tutto è stabile,
perché è un ordinario addestramento supervisionato: non ha nessuno dei problemi
dei metodi che imparano dei voti, cioè il bersaglio che si sposta mentre lo
insegui e i voti che crescono senza fermarsi, tipici della triade fatale. È poi
efficiente: ogni dimostrazione insegna subito qualcosa, mentre un agente che
esplora spreca migliaia di tentativi. Infine è sicura, dato che non serve far
provare al sistema azioni a caso nel mondo vero.

Il metodo funziona a una condizione, che nessuno scrive perché sembra ovvia: le
situazioni da affrontare domani devono essere quelle dell'elenco di oggi. Non è
il mondo, però, a scegliere queste situazioni: il punto in cui ci si trova un
istante dopo dipende dall'azione appena compiuta, e le azioni di chi ha
imparato non sono quelle dell'esperto.

`````

`````{tab} Superiore

Sia $\mathcal{D} = \{(s_i, a_i)\}$ un insieme di dimostrazioni prodotte da una
policy esperta $\pi^\star$. La **clonazione comportamentale** (*behavioral
cloning*) stima la policy

$$
\hat\pi = \arg\min_{\pi} \; \mathbb{E}_{(s,a)\sim\mathcal{D}}
\big[\, \ell\big(\pi(s),\, a\big) \,\big],
$$

dove $\ell$ è la cross-entropia per azioni discrete o l'errore quadratico per
azioni continue. Nella formula non compaiono ricompense, né l'equazione di
Bellman, né il bootstrapping: [è un problema di regressione o di
classificazione, e ne eredita la stabilità e gli strumenti già
noti]{.pt-matita}.

Lo stesso schema compare in tre punti. Nella {doc}`sezione sulla ricerca ad
albero Monte Carlo <mcts-alphago>`, la rete di policy di AlphaGo è
pre-addestrata in modo supervisionato su partite umane, prima del *self-play*.
Nel post-addestramento dei modelli linguistici, la fase di *supervised
fine-tuning* che precede l'RLHF è clonazione comportamentale su dimostrazioni
scritte da persone. Infine, nella {doc}`sezione sull'RL offline
<offline-rl>`, la componente supervisionata del Decision Transformer adotta la
stessa formulazione, condizionata sul ritorno desiderato.

Il problema sta tutto in un'ipotesi nascosta, la stessa di ogni apprendimento
supervisionato: che i dati siano indipendenti e identicamente distribuiti
(i.i.d.). Qui i dati non lo sono, perché gli stati che l'agente incontrerà
dipendono dalle azioni che avrà scelto. La distribuzione degli stati è indotta
dalla policy e non fissata dal mondo, e quella dell'allievo non coincide con
quella del maestro.

`````

## Il problema: gli errori si compongono

La difficoltà della clonazione è che gli errori si compongono invece di
sommarsi: ogni errore porta l'agente in uno stato poco familiare, dove l'errore
successivo è più grande.

`````{tab} Elementare

Stai imparando a guidare guardando un pilota bravissimo, uno che non esce mai
dalla corsia. In tutte le ore registrate la sua auto resta al centro della
strada, e non c'è un solo fotogramma in cui sia storta e vada raddrizzata.

Poi tocca a te. Al primo dosso ti sposti di venti centimetri dal centro, cioè
pochissimo, ma non hai mai visto una scena così: fai una correzione plausibile
e sbagliata, e ti ritrovi a quaranta centimetri. Questa posizione ti è ancora
meno familiare, e la correzione successiva sbaglia di più. Dopo dieci secondi
sei nel fosso.

Eppure ogni tua sterzata, confrontata con quella del pilota, sbagliava di
pochissimo. [Il guaio sta nel punto in cui ogni sbaglio ti lascia: un tratto
di strada che conosci meno, dove lo sbaglio successivo sarà più
grande]{.pt-matita}. Su una curva sola l'effetto non si nota; su un'ora di
autostrada decide se arrivi a destinazione o esci di strada.

C'è qui un paradosso: più il maestro è bravo, peggio è. Chi non sbaglia mai non
si trova mai a dover rimediare, e quindi non ti mostra proprio l'unica cosa che
ti servirà. Prendere un pilota scarso, però, peggiora le cose: ti mostra sì
come si finisce storti, ma intanto gli copi i vizi. Quello che serve è il pilota
bravo messo nei guai.

Allora fai salire il pilota accanto a te, e guidi tu. In ogni punto del
percorso, compresi quelli in cui ti trovi in difficoltà, gli chiedi che cosa
avrebbe fatto lì, e le sue risposte vanno in un quaderno, insieme alle
registrazioni vecchie; prima del giro successivo impari di nuovo da tutto il
quaderno. Giro dopo giro il quaderno si riempie delle strade che percorri tu, e
ci si ferma quando non finisci più in posti nuovi.
Questo procedimento si chiama **DAgger**, da *Dataset Aggregation*, cioè
«accumulare dati».

Alla fine non tieni per forza il modo di guidare imparato all'ultimo giro:
provi su una strada mai percorsa quello di ciascun giro, e tieni il migliore.
Il metodo richiede ore di lavoro del pilota, che deve restare accanto a te a
rispondere: l'archivio delle vecchie registrazioni non basta più.

C'è però un limite oltre il quale nemmeno il pilota può aiutarti. Finché le
ruote restano sull'asfalto, per quanto l'auto sia storta, lui sa raddrizzarla,
e uno sbaglio isolato costa poco e ha un effetto che si esaurisce subito. Se
invece la sbandata ti manda contro il guard rail, averlo seduto accanto non
serve a niente: da un'auto ferma fra i rottami nessuna sterzata riporta in
corsia. Il quaderno si riempie comunque delle situazioni giuste, ma niente
garantisce che da quelle situazioni si possa tornare indietro.

C'è poi un modo diverso di guardare il pilota: invece di copiare i movimenti
delle sue mani, ci si chiede che cosa voglia ottenere. Si chiama
**apprendimento per rinforzo inverso** (*inverse reinforcement learning*), e si
dice «inverso» perché di solito da una ricompensa si ricava un modo di guidare,
mentre qui si va nel verso opposto. È un metodo più laborioso, ma si adatta
meglio a una strada che cambia un poco: un obiettivo si può portare su un'altra
strada, una raccolta di reazioni no. Il difetto è che gli obiettivi capaci di
spiegare quella guida sono infiniti. Il caso più estremo è l'obiettivo che non
chiede niente: se ogni viaggio vale zero, il pilota guida in modo perfetto, ma
lo stesso vale per chiunque altro.

Non basta nemmeno una richiesta più severa: se pretendi che l'obiettivo metta
tutti i viaggi possibili nello stesso ordine in cui li metterebbe il pilota,
dal migliore al peggiore, gli obiettivi che restano sono ancora infiniti. Ci
sono quelli che dicono la stessa cosa in un'altra unità di misura, come contare
in euro invece che in centesimi, e quelli che distribuiscono lungo la strada
piccole ricompense la cui somma, fra le stesse due città, non dipende dal
percorso.

Ad esempio, a ogni città si assegna un punteggio (Torino 3, Milano 5, Bologna
4), e a ogni tappa si riceve come ricompensa la differenza fra il punteggio
d'arrivo e quello di partenza: da Torino a Milano più due, da Milano a Bologna
meno uno. Comunque si vada da Torino a Bologna, la somma di queste ricompense è
più uno, cioè il punteggio di Bologna meno quello di Torino, e quindi non cambia
quale viaggio sia il migliore. Guardando soltanto come guida il pilota, non c'è
modo di scegliere uno di questi obiettivi: spiegano tutti la stessa guida.

`````

`````{tab} Superiore

Formalmente, la clonazione minimizza l'errore sotto la distribuzione di stati
$d_{\pi^\star}$ indotta dall'esperto, mentre al momento dell'uso l'agente opera
sotto $d_{\hat\pi}$, indotta dalla propria policy. Si tratta di uno
**spostamento di distribuzione** (*distributional shift*) con una particolarità:
a causarlo è il modello stesso. Il mondo non cambia; è la policy a portarsi in
una regione che non conosce, e più sbaglia più vi si addentra.

Il risultato che inquadra il problema si deve a Ross e Bagnell
{cite}`ross2010efficient`, e non al lavoro del 2011, che è citato più spesso ma
lo riprende come premessa. Se la policy
appresa ha un tasso d'errore $\epsilon$ sotto la distribuzione dell'esperto, e
il costo di un singolo passo è limitato, su un orizzonte $T$ [il costo
aggiuntivo della clonazione comportamentale cresce, nel caso peggiore e con un
limite stretto, come $O(\epsilon T^2)$]{.pt-matita}. Il fattore $T$ in più
rispetto al caso ideale, $O(\epsilon T)$, è l'effetto della composizione degli
errori, e su orizzonti lunghi la differenza fra $T$ e $T^2$ distingue un
sistema che funziona da uno che fallisce.

**DAgger** (*Dataset Aggregation*), proposto da Ross, Gordon e Bagnell nel 2011
{cite}`ross2011reduction`, elimina il termine in più con un'idea semplice:
iterare. Si addestra una policy sulle dimostrazioni, la si esegue per
raccogliere gli stati che visita, si chiede all'esperto l'azione corretta in
quegli stati, si aggiunge tutto al dataset e si riaddestra. Ripetendo il ciclo,
la distribuzione di addestramento converge a quella d'uso, e la garanzia torna
lineare in $T$ se la costante $u$, che misura quanto può costare un singolo
errore, non cresce con $T$. Dopo $N$ iterazioni il limite è

$$
C(\hat\pi) \;\le\; C(\pi^\star) + u\,T\,\epsilon_N + O(1),
$$

dove $C$ è il costo atteso di una policy sull'orizzonte $T$. Si tratta di un
danno da contenere e non di un ritorno da massimizzare: per questo $C(\hat\pi)$
sta a sinistra della disuguaglianza, che lo limita dall'alto. Nel lavoro
originale questa quantità si chiama $J$.

Il termine $\epsilon_N$ è l'errore della migliore policy *col senno di poi*,
e non l’$\epsilon$ misurato sotto la distribuzione dell'esperto: si misura
sulla media di tutte le distribuzioni di stati accumulate nelle $N$ iterazioni.
È piccolo solo se la classe di policy ne contiene una che imita l'esperto
anche sugli stati visitati dalle policy apprese.

Che le policy prodotte si avvicinino a quel valore non è automatico: lo
assicura il fatto che le iterazioni si comportano come un algoritmo
*no-regret*, cioè con rimpianto medio che tende a zero nel senso
dell'apprendimento online (la sezione «Imparare un esempio alla volta» di
{doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>`). Perché il
resto sia $O(1)$ serve un numero di iterazioni $N$ dell'ordine di $u\,T$, a
meno di fattori logaritmici.

La garanzia, poi, riguarda la migliore delle policy prodotte lungo la
sequenza, e non necessariamente l'ultima: per questo, in pratica, la policy
da tenere si sceglie su un insieme di validazione.

La costante $u$ misura di quanto un singolo errore può peggiorare il costo che
l'esperto accumula da quel punto fino alla fine dell'orizzonte (il
*cost-to-go*). Nei compiti recuperabili, in cui da un errore ci si riprende,
$u$ è $O(1)$ e la garanzia è effettivamente lineare. Se invece un errore porta
in uno stato da cui non si torna (l'auto ribaltata nel fosso, che nessuna
sterzata riporta in corsia), $u$ può crescere come $T$, e la crescita ridiventa
quadratica.

Consideriamo l'ipotesi in un caso concreto: uno scarto che, lasciato a sé,
cresce a ogni passo, e un controllore esperto che lo riporta verso lo zero da
qualunque punto, moltiplicandolo ogni volta per $0{,}85$. In un sistema così
l'ipotesi è soddisfatta: un errore isolato costa una quantità
limitata e indipendente dall'orizzonte, e poche iterazioni di DAgger bastano a
tornare al livello dell'esperto. Nei compiti non recuperabili, invece, DAgger
raccoglie comunque gli stati pertinenti, ma non garantisce che da essi si possa
rientrare.

Si noti che DAgger richiede un esperto da interrogare durante l'addestramento, e
non soltanto un archivio di registrazioni. Nella maggior parte dei casi pratici
quell'esperto è una persona, e il costo si sposta dalla raccolta dei dati al
tempo di chi fa da esperto.

L’**apprendimento per rinforzo inverso** (*inverse reinforcement learning*), o
RL inverso, affronta lo stesso problema per un'altra via: invece di stimare la
policy, ricava la funzione di ricompensa che rende ottimale il comportamento
osservato, e poi la massimizza con i metodi consueti del reinforcement
learning. Il calcolo è più costoso, ma il risultato è più robusto: la
ricompensa è una descrizione compatta e trasferibile dell'obiettivo, mentre la
policy è una tabella di reazioni valida soltanto negli stati già osservati.
Se l'ambiente cambia di poco, la ricompensa resta valida, mentre la policy
perde efficacia. Per una ragione analoga anche l'RLHF, dopo la fase
supervisionata, impara una ricompensa, che però ricava dai confronti fra
risposte e non dal comportamento osservato.

L'RL inverso classico deve risolvere un problema di RL completo a ogni
aggiornamento della ricompensa candidata, in un ciclo interno. **GAIL**
{cite}`ho2016generative` elimina questo ciclo dando all'imitazione la forma di
una GAN: un discriminatore $D(s,a)$ impara a distinguere le coppie prodotte
dalla policy da quelle dell'esperto, e la policy si addestra con un metodo
a gradiente di policy, usando $-\log D(s,a)$ come ricompensa. Il problema
complessivo è

$$
\min_\pi \max_D \; \mathbb{E}_{\pi}\big[\log D(s,a)\big] +
\mathbb{E}_{\pi^\star}\big[\log(1 - D(s,a))\big] - \lambda\,\mathcal{H}(\pi),
$$

dove $\mathcal{H}(\pi)$ è l'entropia causale della policy e $\lambda\ge 0$ ne
regola il peso. Come DAgger, GAIL impara sugli stati visitati dalla policy, e
per questo sfugge alla composizione degli errori. A differenza di DAgger non ha
bisogno di un esperto da interrogare, ma richiede molte interazioni con
l'ambiente.

L'RL inverso ha però un limite strutturale, noto fin dal lavoro che ne ha
introdotto i primi algoritmi {cite}`ng2000algorithms`: senza altri criteri, il
problema è **mal posto**. Infinite funzioni di ricompensa rendono ottimo lo
stesso comportamento osservato, a cominciare da quella identicamente nulla,
sotto la quale ogni policy è ottima: l'insieme delle ricompense compatibili
con una policy osservata è un poliedro, e non una soluzione unica.

Nemmeno una richiesta molto più forte, cioè che resti invariato l'ordinamento
di *tutte* le policy, porta a una risposta unica. La ricompensa resta
determinata soltanto a meno di una scala positiva, di un termine di *shaping
potential-based* e, quando dipende anche dallo stato d'arrivo, di una
ridistribuzione fra gli stati d'arrivo che non ne cambia il valore atteso. Ng,
Harada e Russell {cite}`ng1999policy` dimostrano che quel termine di shaping è
innocuo; che l'ambiguità si fermi lì è un risultato recente
sull'identificabilità della ricompensa {cite}`skalse2023misspecification`.

La stessa proprietà ricompare nella {doc}`sezione sull'esplorazione
<esplorazione-e-ricompensa>`, dove si dimostra che aggiungere alla ricompensa un
termine della forma $\gamma\Phi(s')-\Phi(s)$ lascia invariata la policy
ottima, *per qualunque* $\Phi$. Lì la proprietà è una garanzia, perché permette
di guidare l'agente senza alterarne l'obiettivo; nell'RL inverso, letta al
rovescio, definisce l'ambiguità che il metodo non può sciogliere.

Nella pratica l'ambiguità si risolve imponendo un criterio di preferenza.
L’**apprendimento per apprendistato** (*apprenticeship learning*) di Abbeel e
Ng {cite}`abbeel2004apprenticeship` rinuncia a trovare una ricompensa unica:
cerca una policy i cui valori attesi delle caratteristiche,
$\boldsymbol{\mu}(\pi)=
\mathbb{E}\big[\sum_t\gamma^t\boldsymbol{\phi}(s_t)\mid\pi\big]$, siano vicini
a quelli dell'esperto. La condizione basta, perché per ogni ricompensa lineare
nelle caratteristiche, $r(s)=\mathbf{w}^{\top}\boldsymbol{\phi}(s)$ con
$\lVert\mathbf{w}\rVert_1\le 1$, lo scarto fra i valori delle due policy non
supera $\lVert\boldsymbol{\mu}(\pi)-\boldsymbol{\mu}(\pi^\star)\rVert_\infty$
(disuguaglianza di Hölder).

L’**RL inverso a massima entropia** (*maximum entropy IRL*) di Ziebart e
colleghi {cite}`ziebart2008maximum` sceglie invece, fra le distribuzioni sulle
traiettorie che rispettano quel vincolo, quella di entropia massima, cioè quella
che non assume nulla oltre a ciò che i dati impongono. Nel caso deterministico
questa distribuzione è
$P(\tau)\propto\exp\big(\mathbf{w}^{\top}\mathbf{f}(\tau)\big)$, dove
$\mathbf{f}(\tau)$ sono le caratteristiche accumulate lungo la traiettoria.
GAIL ne è la versione in cui la ricompensa non viene resa esplicita e il
vincolo è imposto dal discriminatore.

`````

## In pratica: che cosa succede appena si esce da ciò che il maestro ha mostrato

Un modello minimale permette di verificare che l'allievo, fuori da ciò che il
maestro ha mostrato, sbaglia sempre di più. Il modello è un'auto che sbanda,
descritta da pochissimi numeri.

La posizione dell'auto, cioè lo stato del sistema, è data da un unico numero, lo
scarto $s$ rispetto al centro della corsia. Il valore zero indica che l'auto è
dritta in mezzo alla corsia, e più il numero si allontana da zero, in positivo o
in negativo, più l'auto è storta. Il sistema è instabile, cioè lasciato a sé
peggiora invece di tornare a posto: senza correzioni, a ogni passo lo scarto si
moltiplica per $1{,}25$. Indichiamo con $a$ la correzione applicata, che si
somma allo stato: al passo successivo lo scarto vale $1{,}25\,s + a$.

Da questa regola si ricava una soglia critica. A ogni passo il sistema aggiunge
allo scarto un quarto dello scarto stesso ($1{,}25 - 1 = 0{,}25$). Perché
l'auto si raddrizzi invece di storcersi ancora, la correzione deve almeno
cancellare questa aggiunta, cioè deve valere almeno un quarto dello scarto.

L'esperto è un pilota automatico che sa che cosa fare ovunque, anche
lontanissimo da zero. La sua regola è correggere in proporzione allo scarto, in
modo da riportarlo ogni volta all’$85\%$ del valore precedente. A $s = 3$, ad
esempio, corregge di $1{,}2$, e il calcolo lo conferma: $1{,}25 \times 3 =
3{,}75$, meno $1{,}2$ fa $2{,}55$, cioè l’$85\%$ di $3$. A $s = 20$ corregge di
$8$, e così via. Poiché è bravo, l'esperto non si allontana mai dallo zero.
Dopo quindici dei quaranta passi del percorso introduciamo poi una folata di
vento, che l'esperto non ha mai incontrato nelle sue registrazioni.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

INSTABILE, RUMORE, ORIZZONTE, RAFFICA = 1.25, 0.02, 40, 4.0

def esperto(s):
    """Un controllore vero: sa cosa fare ovunque, anche lontano da zero."""
    return -(INSTABILE - 0.85) * s

def episodio(politica, s0, g, raffica=False):
    s, stati, azioni = s0.clone(), [], []
    for t in range(ORIZZONTE):
        if raffica and t == 15:
            s = s + RAFFICA                 # una folata che l'esperto non ha mai preso
        with torch.no_grad():
            a = politica(s)
        stati.append(s.clone()); azioni.append(esperto(s))   # l'esperto etichetta
        s = INSTABILE * s + a + RUMORE * torch.randn(s.shape, generator=g)
    return torch.cat(stati), torch.cat(azioni), s

def rete():
    return nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, 1))

def allena(politica, S, A, passi=2000):
    ott = torch.optim.Adam(politica.parameters(), lr=3e-3)
    for _ in range(passi):
        ott.zero_grad(); F.mse_loss(politica(S), A).backward(); ott.step()

torch.manual_seed(0)
g = torch.Generator().manual_seed(1)
avvio = lambda n: torch.randn(n, 1, generator=g) * 0.3

# le dimostrazioni: l'esperto è bravo, quindi non si allontana mai da zero
S_dim, A_dim, _ = episodio(esperto, avvio(64), g)
print(f"stati dimostrati: fra {S_dim.min():+.2f} e {S_dim.max():+.2f}")

politica = rete()
allena(politica, S_dim, A_dim)
with torch.no_grad():
    print(f"errore per singolo passo sugli stati dimostrati: "
          f"{F.mse_loss(politica(S_dim), A_dim).item():.6f}  (praticamente perfetto)")
    # fuori dalla fascia dimostrata: che cosa propone, e che cosa servirebbe?
    for x in (3.0, 4.0, 20.0):
        fuori = torch.tensor([[x]])
        print(f"a s={x:5.1f}: l'esperto direbbe {esperto(fuori).item():+7.3f}, "
              f"la clonazione dice {politica(fuori).item():+.3f} "
              f"(per rientrare servirebbe piu' di {0.25 * x:.2f})")

_, _, fe = episodio(esperto, avvio(64), g, raffica=True)
_, _, fc = episodio(politica, avvio(64), g, raffica=True)
print(f"\ndopo la folata: |stato| finale esperto {fe.abs().mean():.3f}, "
      f"clonazione {fc.abs().mean():.1f}")

# DAgger: si aggiungono le situazioni in cui e' finito L'ALLIEVO, etichettate
# dall'esperto. Sono proprio quelle che le dimostrazioni non contenevano.
S_tot, A_tot = S_dim, A_dim
for iterazione in (1, 2, 3):
    S_v, A_v, _ = episodio(politica, avvio(64), g, raffica=True)
    S_tot, A_tot = torch.cat([S_tot, S_v]), torch.cat([A_tot, A_v])
    allena(politica, S_tot, A_tot, passi=1500)
    _, _, f = episodio(politica, avvio(64), g, raffica=True)
    print(f"dopo l'iterazione {iterazione} di DAgger: "
          f"|stato| finale {f.abs().mean():.3f}")

# Controllo, e vale quanto l'esperimento: quel 74,6 è UN seme, e la folata
# gliela diamo noi. Che cosa succede su otto semi, e senza la folata?
def prova(seme):
    torch.manual_seed(seme)
    g = torch.Generator().manual_seed(seme + 1)
    avvio = lambda n: torch.randn(n, 1, generator=g) * 0.3
    S, A, _ = episodio(esperto, avvio(64), g)
    pol = rete(); allena(pol, S, A)
    _, _, e_senza = episodio(esperto, avvio(64), g)          # esperto, nessuna folata
    _, _, c_senza = episodio(pol, avvio(64), g)              # clonazione, nessuna folata
    _, _, c_con = episodio(pol, avvio(64), g, raffica=True)  # clonazione, con folata
    return (e_senza.abs().mean().item(), c_senza.abs().mean().item(),
            c_con.abs().mean().item())

esiti = [prova(s) for s in range(8)]
for nome, colonna in (("esperto, senza folata   ", 0),
                      ("clonazione, senza folata", 1),
                      ("clonazione, con folata  ", 2)):
    v = sorted(e[colonna] for e in esiti)
    print(f"{nome}: mediana {(v[3] + v[4]) / 2:.4g}, da {v[0]:.4g} a {v[-1]:.4g}")
```

Nelle stampe la scrittura `|stato|`, con le due barre verticali, indica quanto
è grande lo scarto, indipendentemente dal lato verso cui l'auto è storta.

Gli stati visitati dall'esperto restano in una fascia strettissima, fra
$-1{,}00$ e $+0{,}71$. Su questa fascia la clonazione impara perfettamente:
l'errore per singolo passo è $0{,}000000$, e qualunque valutazione fatta sui
dati di addestramento direbbe che il modello è impeccabile.

A $s = 3{,}0$, però, dove non è mai stata, la clonazione propone $0{,}824$,
mentre l'esperto correggerebbe di $1{,}200$: è una correzione più debole di
quasi un terzo. La differenza sembra piccola, e invece porta il sistema al
limite. Il minimo che serve a raddrizzarsi, a $s = 3$, è un quarto di $3$, cioè
$0{,}75$, e la clonazione lo supera appena. (Da qui in poi consideriamo solo
l'ampiezza della correzione e non il segno, perché la direzione è sempre la
stessa: verso il centro della corsia.)

Poco più in là la clonazione non supera più quel minimo. Fuori dalla fascia
che la rete ha visto, infatti, la correzione proposta non cresce insieme allo
scarto ma si appiattisce: a $s = 4$ propone $0{,}904$ dove ne servirebbe
$1{,}00$, e a $s = 20$ propone ancora $1{,}015$ dove ne servirebbero $5{,}00$.
Oltre quel punto lo scarto cresce, e più cresce più si allontana da ciò che la
clonazione conosce. La folata, che vale $4{,}0$, porta di colpo l'auto proprio
in quella regione instabile.

Dopo la folata l'esperto torna a $0{,}071$, mentre [la clonazione finisce a
$74{,}6$, cioè mille volte più lontano dal centro della corsia, pur avendo un
errore per singolo passo pari a zero]{.pt-matita}.

Le tre iterazioni di DAgger portano lo stato finale a $0{,}102$, $0{,}077$ e
$0{,}082$. Far etichettare all'esperto gli stati in cui era finito l'allievo
basta a tornare al livello del maestro. Il modello, il modo di misurare
l'errore e il procedimento di ottimizzazione sono rimasti gli stessi: a
cambiare sono state le situazioni incluse negli esempi.

### Che cosa questo esperimento dimostra, e che cosa no

In primo luogo, il valore $74{,}6$ è il risultato di un singolo seme casuale.
Ripetendo la prova da capo con otto semi diversi, lo stato finale della
clonazione dopo la folata ha mediana $322$ e varia da $76$ a $473$: il valore
del singolo seme sta addirittura sotto il più basso degli otto, e la mediana è
oltre quattro volte più grande. La conclusione qualitativa non cambia: in tutti
e otto i casi la clonazione finisce fuori strada, oltre mille volte più
lontano dello $0{,}071$ raggiunto dall'esperto nella prova con un seme solo. La
cifra precisa, però, dipende dalla singola esecuzione, e quella mostrata fa per
giunta apparire il problema più piccolo di quanto sia.

In secondo luogo, e questo conta di più, senza la folata non succede niente.
Sugli stessi otto semi la clonazione chiude con mediana
$0{,}0285$ (fra $0{,}024$ e $0{,}031$) e l'esperto con mediana $0{,}0318$. I due
valori non solo sono dello stesso ordine, ma su questi otto semi l'allievo fa
perfino un po’ meglio del maestro: segno che la differenza è rumore. Il fosso
arriva solo quando qualcosa porta l'allievo fuori dalla fascia dimostrata. In
questo esperimento a portarcelo è una perturbazione esterna, decisa da noi, che
in un colpo solo lo sposta a quattro volte il bordo della fascia.

Nella guida reale, invece, l'allievo esce dalla fascia gradualmente, un errore
alla volta. Per questa situazione esiste un risultato teorico, che poggia su
questo ragionamento: le occasioni di sbagliare sono tante
quanti i passi del percorso, e ogni singolo errore non pesa una volta sola,
perché lascia l'allievo in una zona che non conosce per tutti i passi
rimanenti.

Gli errori possibili sono quindi molti, e ciascuno pesa a lungo: le due
quantità si moltiplicano invece di sommarsi. Per questo il danno, nel caso
peggiore, cresce come il quadrato della durata del percorso, e non in modo
proporzionale: su un tragitto dieci volte più lungo non decuplica, ma si
moltiplica per cento. Lo scenario peggiore si verifica davvero, ma non dove un
errore si riassorbe: lì il danno torna a crescere in proporzione alla durata.

La folata è un espediente: il modo più rapido di mettere
l'allievo dove non è mai stato, per mostrare che cosa succede una volta che si
trova lì. Ciò che l'esperimento dimostra, e lo dimostra bene, è la seconda metà
del ragionamento: [fuori dalle situazioni che il maestro ha mostrato l'allievo
sbaglia in modo sistematico]{.pt-matita}, e su un sistema instabile sbagliare
in modo sistematico è irrecuperabile. La prima metà, cioè che a portarlo fuori
bastino i suoi stessi errori, resta un risultato teorico, che il codice
dell'esperimento non prova.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La clonazione comportamentale è la scorciatoia più ovvia: si registra
  qualcuno che sa fare il lavoro, si annota «in questa situazione, questa
  mossa», e da quel momento il problema diventa indovinare la risposta giusta,
  invece di imparare per tentativi. È stabile, sicura e richiede pochi dati, e
  l'hai già incontrata due volte, nel primo AlphaGo e negli assistenti
  conversazionali.
- Il punto debole sta in un'ipotesi che nessuno dichiara: che le situazioni
  siano sempre le stesse, decise dal mondo. L'ipotesi è falsa, perché le
  situazioni che incontri dipendono dalle azioni che hai fatto, e le azioni
  dell'allievo non sono quelle del maestro.
- Da qui nasce la composizione degli errori: un errore piccolo ti porta in un
  posto che conosci meno, dove sbagli di più, e lo sbaglio più grande ti porta
  ancora più lontano. Gli errori non si sommano ma si compongono, e su un
  percorso lungo fanno la differenza fra un sistema che funziona e uno che
  fallisce.
- C'è poi un paradosso: più l'esperto è bravo, meno insegna a rimediare,
  perché non si trova mai a doverlo fare. Il pilota che non esce mai di corsia
  non ti mostra mai come si raddrizza l'auto.
- Il rimedio si chiama DAgger: si fa guidare l'allievo, si guarda dove va a
  finire, e si chiede al maestro che cosa avrebbe fatto *lì*. Il modello e il
  modo di allenarlo restano gli stessi; cambiano le situazioni che entrano fra
  gli esempi. Serve però un maestro disponibile a rispondere, e non soltanto un
  archivio di registrazioni. Il metodo funziona inoltre finché dallo sbaglio si
  può tornare: nessuno riporta in corsia un'auto finita contro il guard rail.
- C'è un'altra strada: invece di copiare le azioni, imparare la ricompensa, cioè
  che cosa l'esperto stesse cercando di ottenere. È più laborioso, ma si adatta
  meglio se il mondo cambia un po’, perché descrive l'obiettivo e non soltanto
  le reazioni. Ha però un difetto suo: gli obiettivi che spiegano lo stesso
  comportamento sono infiniti, e guardando soltanto il comportamento non si
  possono distinguere.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La clonazione comportamentale trasforma il controllo in apprendimento
  supervisionato: sulle coppie (stato, azione dell'esperto) si minimizza
  l'errore. È stabile, efficiente nei dati e sicura, ed è già stata usata due
  volte (la rete di policy iniziale di AlphaGo, la fase supervisionata che
  precede l'RLHF); la riprenderà il Decision Transformer nell'RL offline.
- L'ipotesi che cade è quella di dati i.i.d.: la distribuzione degli stati è
  indotta dalla policy e non fissata dal mondo, e quella dell'allievo non
  coincide con quella del maestro.
- Da qui la composizione degli errori: un errore piccolo porta in uno stato
  poco familiare, dove l'errore è più grande, e così via. Nel caso peggiore il
  costo cresce come $O(\epsilon T^2)$ invece di $O(\epsilon T)$.
- Ne segue un paradosso: più l'esperto è bravo, meno insegna a rimediare,
  perché non si trova mai nella condizione di doverlo fare.
- DAgger elimina il termine in più iterando: esegue la policy, chiede
  all'esperto che cosa fare negli stati così raggiunti, aggiunge le nuove
  coppie al dataset e riaddestra. Richiede un esperto interrogabile, non solo
  un archivio; e la garanzia lineare vale a patto che il compito sia
  recuperabile, altrimenti la costante $u$ del limite cresce con $T$ e si torna
  alla crescita quadratica.
- L’RL inverso affronta lo stesso problema per un'altra strada: impara la
  ricompensa invece della policy. È più costoso, ma più trasferibile, perché
  una ricompensa descrive l'obiettivo mentre una policy descrive solo delle
  reazioni. Una ragione analoga porta l'RLHF oltre la fase supervisionata, con
  una ricompensa imparata dai confronti fra risposte e non dal comportamento.
  L'RL inverso è però mal posto: dalla sola policy osservata le ricompense
  compatibili formano un poliedro (inclusa quella nulla), e anche imponendo di
  preservare l'ordinamento di *tutte* le policy restano indeterminati una
  scala positiva, un termine di shaping potential-based e una ridistribuzione
  fra gli stati d'arrivo che non ne cambia il valore atteso.
```
`````
